from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Depends
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import asyncio
import aiofiles
import uuid
import json
import time
import logging
from pathlib import Path
import numpy as np
from PIL import Image
import io
import redis
from datetime import datetime, timedelta
import hashlib
import os
from contextlib import asynccontextmanager

# Import our production model
sys.path.append(str(Path(__file__).parent.parent / 'ml_model'))
from production_car_model import ProductionCarPredictor, PredictionResult, DamageType, ConditionLevel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('production_app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379')
    MODEL_PATH = os.getenv('MODEL_PATH', '../models/best_car_condition_model.pth')
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
    CACHE_TTL = 3600  # 1 hour
    MAX_CONCURRENT_PREDICTIONS = 10
    RATE_LIMIT_PER_MINUTE = 60

# Pydantic models for API
class AssessmentRequest(BaseModel):
    """Request model for car assessment"""
    include_uncertainty: bool = Field(default=True, description="Include uncertainty scores")
    enhance_image: bool = Field(default=True, description="Apply image enhancement")
    detailed_analysis: bool = Field(default=True, description="Include detailed damage analysis")

class DamageInfo(BaseModel):
    """Damage information model"""
    type: str
    confidence: float
    severity: str
    location: Optional[str] = None

class AssessmentResponse(BaseModel):
    """Response model for car assessment"""
    request_id: str
    timestamp: datetime
    overall_condition: str
    confidence_score: float
    uncertainty_score: float
    cleanliness_score: float
    paint_condition: str
    body_condition: str
    detected_damages: List[DamageInfo]
    processing_time: float
    image_quality: Dict[str, float]
    recommendations: List[str]
    metadata: Dict[str, Any]

class BatchAssessmentRequest(BaseModel):
    """Batch assessment request model"""
    options: AssessmentRequest = AssessmentRequest()
    max_concurrent: int = Field(default=5, le=10)

class SystemStatus(BaseModel):
    """System status model"""
    status: str
    model_loaded: bool
    active_predictions: int
    cache_size: int
    uptime: float
    version: str

# Global variables
predictor: Optional[ProductionCarPredictor] = None
redis_client: Optional[redis.Redis] = None
active_predictions = 0
app_start_time = time.time()

# Rate limiting
rate_limit_store = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global predictor, redis_client
    
    # Startup
    logger.info("Starting Production Car Assessment API")
    
    try:
        # Initialize Redis
        redis_client = redis.from_url(Config.REDIS_URL, decode_responses=True)
        await asyncio.get_event_loop().run_in_executor(None, redis_client.ping)
        logger.info("Redis connection established")
    except Exception as e:
        logger.warning(f"Redis connection failed: {e}. Running without cache.")
        redis_client = None
    
    # Initialize model
    try:
        predictor = ProductionCarPredictor()
        if Path(Config.MODEL_PATH).exists():
            predictor.load_model(Config.MODEL_PATH)
            logger.info("Production model loaded successfully")
        else:
            logger.warning("Model file not found. Creating dummy model for testing.")
            from production_car_model import ProductionCarConditionModel
            predictor.model = ProductionCarConditionModel().to(predictor.device)
            predictor.model.eval()
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Production Car Assessment API")
    if redis_client:
        redis_client.close()

# Initialize FastAPI app
app = FastAPI(
    title="Production Car Condition Assessment API",
    description="Advanced AI-powered car condition assessment system",
    version="2.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Security
security = HTTPBearer(auto_error=False)

# Utility functions
def generate_request_id() -> str:
    """Generate unique request ID"""
    return str(uuid.uuid4())

def get_client_ip(request) -> str:
    """Get client IP address"""
    forwarded = request.headers.get('X-Forwarded-For')
    if forwarded:
        return forwarded.split(',')[0].strip()
    return request.client.host

def check_rate_limit(client_ip: str) -> bool:
    """Check rate limiting"""
    now = time.time()
    minute_ago = now - 60
    
    if client_ip not in rate_limit_store:
        rate_limit_store[client_ip] = []
    
    # Clean old requests
    rate_limit_store[client_ip] = [
        req_time for req_time in rate_limit_store[client_ip] 
        if req_time > minute_ago
    ]
    
    # Check limit
    if len(rate_limit_store[client_ip]) >= Config.RATE_LIMIT_PER_MINUTE:
        return False
    
    # Add current request
    rate_limit_store[client_ip].append(now)
    return True

async def cache_get(key: str) -> Optional[str]:
    """Get value from cache"""
    if not redis_client:
        return None
    try:
        return await asyncio.get_event_loop().run_in_executor(
            None, redis_client.get, key
        )
    except Exception as e:
        logger.warning(f"Cache get error: {e}")
        return None

async def cache_set(key: str, value: str, ttl: int = Config.CACHE_TTL):
    """Set value in cache"""
    if not redis_client:
        return
    try:
        await asyncio.get_event_loop().run_in_executor(
            None, redis_client.setex, key, ttl, value
        )
    except Exception as e:
        logger.warning(f"Cache set error: {e}")

def generate_cache_key(image_data: bytes, options: AssessmentRequest) -> str:
    """Generate cache key for image and options"""
    image_hash = hashlib.md5(image_data).hexdigest()
    options_hash = hashlib.md5(options.json().encode()).hexdigest()
    return f"assessment:{image_hash}:{options_hash}"

def validate_image(file: UploadFile) -> None:
    """Validate uploaded image"""
    # Check file size
    if file.size and file.size > Config.MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large")
    
    # Check file extension
    if file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in Config.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed: {Config.ALLOWED_EXTENSIONS}"
            )

def generate_recommendations(result: PredictionResult) -> List[str]:
    """Generate recommendations based on assessment"""
    recommendations = []
    
    # Damage-based recommendations
    if DamageType.RUST in result.damage_types:
        recommendations.append("Address rust spots immediately to prevent spreading")
    if DamageType.SCRATCH in result.damage_types:
        recommendations.append("Consider professional scratch repair")
    if DamageType.DENT in result.damage_types:
        recommendations.append("Evaluate dent repair options")
    
    # Cleanliness recommendations
    if result.cleanliness_score < 0.5:
        recommendations.append("Professional detailing recommended")
    elif result.cleanliness_score < 0.7:
        recommendations.append("Regular washing and maintenance needed")
    
    # Condition-based recommendations
    if result.overall_condition in [ConditionLevel.POOR, ConditionLevel.CRITICAL]:
        recommendations.append("Professional inspection recommended")
        recommendations.append("Consider comprehensive restoration")
    elif result.overall_condition == ConditionLevel.FAIR:
        recommendations.append("Regular maintenance to prevent deterioration")
    
    # Paint condition recommendations
    if result.paint_condition in [ConditionLevel.POOR, ConditionLevel.CRITICAL]:
        recommendations.append("Paint restoration or repainting may be needed")
    
    if not recommendations:
        recommendations.append("Vehicle appears to be in good condition")
        recommendations.append("Continue regular maintenance schedule")
    
    return recommendations

# API Routes
@app.get("/", response_class=HTMLResponse)
async def root(request):
    """Main page"""
    return templates.TemplateResponse("production_index.html", {"request": request})

@app.get("/health", response_model=SystemStatus)
async def health_check():
    """System health check"""
    cache_size = 0
    if redis_client:
        try:
            cache_size = await asyncio.get_event_loop().run_in_executor(
                None, redis_client.dbsize
            )
        except:
            pass
    
    return SystemStatus(
        status="healthy" if predictor and predictor.model else "degraded",
        model_loaded=predictor is not None and predictor.model is not None,
        active_predictions=active_predictions,
        cache_size=cache_size,
        uptime=time.time() - app_start_time,
        version="2.0.0"
    )

@app.post("/api/v2/assess", response_model=AssessmentResponse)
async def assess_vehicle(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    options: str = None,
    request = None
):
    """Assess vehicle condition from uploaded image"""
    global active_predictions
    
    # Rate limiting
    client_ip = get_client_ip(request)
    if not check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    # Concurrent prediction limit
    if active_predictions >= Config.MAX_CONCURRENT_PREDICTIONS:
        raise HTTPException(status_code=503, detail="Server busy, try again later")
    
    # Validate input
    validate_image(file)
    
    # Parse options
    assessment_options = AssessmentRequest()
    if options:
        try:
            assessment_options = AssessmentRequest.parse_raw(options)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid options: {e}")
    
    request_id = generate_request_id()
    start_time = time.time()
    
    try:
        active_predictions += 1
        
        # Read image data
        image_data = await file.read()
        
        # Check cache
        cache_key = generate_cache_key(image_data, assessment_options)
        cached_result = await cache_get(cache_key)
        
        if cached_result:
            logger.info(f"Cache hit for request {request_id}")
            result_dict = json.loads(cached_result)
            result_dict['request_id'] = request_id
            result_dict['timestamp'] = datetime.now()
            return AssessmentResponse(**result_dict)
        
        # Process image
        if not predictor or not predictor.model:
            raise HTTPException(status_code=503, detail="Model not available")
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(image_data))
        
        # Make prediction
        result = await asyncio.get_event_loop().run_in_executor(
            None, predictor.predict, pil_image
        )
        
        # Generate recommendations
        recommendations = generate_recommendations(result)
        
        # Create response
        response = AssessmentResponse(
            request_id=request_id,
            timestamp=datetime.now(),
            overall_condition=result.overall_condition.value,
            confidence_score=result.confidence_score,
            uncertainty_score=result.uncertainty_score,
            cleanliness_score=result.cleanliness_score,
            paint_condition=result.paint_condition.value,
            body_condition=result.body_condition.value,
            detected_damages=[
                DamageInfo(
                    type=damage.value,
                    confidence=result.damage_confidence.get(damage.value, 0.0),
                    severity="high" if result.damage_confidence.get(damage.value, 0.0) > 0.7 else "medium" if result.damage_confidence.get(damage.value, 0.0) > 0.4 else "low"
                )
                for damage in result.damage_types
            ],
            processing_time=result.processing_time,
            image_quality=result.metadata.get('image_quality', {}),
            recommendations=recommendations,
            metadata={
                'model_info': result.metadata.get('model_info', {}),
                'device': result.metadata.get('device', 'unknown'),
                'client_ip': client_ip,
                'file_size': len(image_data),
                'filename': file.filename
            }
        )
        
        # Cache result
        background_tasks.add_task(
            cache_set, 
            cache_key, 
            response.json(exclude={'request_id', 'timestamp'})
        )
        
        # Log successful prediction
        logger.info(
            f"Prediction completed - ID: {request_id}, "
            f"Time: {result.processing_time:.3f}s, "
            f"Condition: {result.overall_condition.value}, "
            f"Confidence: {result.confidence_score:.3f}"
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction failed for request {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    finally:
        active_predictions -= 1

@app.post("/api/v2/batch-assess")
async def batch_assess_vehicles(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    options: str = None,
    request = None
):
    """Batch assess multiple vehicle images"""
    # Rate limiting
    client_ip = get_client_ip(request)
    if not check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    
    # Validate batch size
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files per batch")
    
    # Parse options
    batch_options = BatchAssessmentRequest()
    if options:
        try:
            batch_options = BatchAssessmentRequest.parse_raw(options)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid options: {e}")
    
    # Process files concurrently
    semaphore = asyncio.Semaphore(batch_options.max_concurrent)
    
    async def process_single_file(file: UploadFile) -> Dict:
        async with semaphore:
            try:
                # Create a mock request for the single assessment
                response = await assess_vehicle(
                    background_tasks=background_tasks,
                    file=file,
                    options=batch_options.options.json(),
                    request=request
                )
                return {
                    'filename': file.filename,
                    'status': 'success',
                    'result': response.dict()
                }
            except Exception as e:
                return {
                    'filename': file.filename,
                    'status': 'error',
                    'error': str(e)
                }
    
    # Process all files
    tasks = [process_single_file(file) for file in files]
    results = await asyncio.gather(*tasks)
    
    return {
        'batch_id': generate_request_id(),
        'timestamp': datetime.now(),
        'total_files': len(files),
        'successful': len([r for r in results if r['status'] == 'success']),
        'failed': len([r for r in results if r['status'] == 'error']),
        'results': results
    }

@app.get("/api/v2/models")
async def get_model_info():
    """Get information about available models"""
    if not predictor:
        return {'error': 'Model not loaded'}
    
    return {
        'model_type': 'ProductionCarConditionModel',
        'version': '2.0.0',
        'capabilities': {
            'damage_detection': True,
            'cleanliness_assessment': True,
            'paint_condition': True,
            'body_condition': True,
            'uncertainty_quantification': True,
            'batch_processing': True
        },
        'supported_damage_types': [dt.value for dt in DamageType],
        'condition_levels': [cl.value for cl in ConditionLevel],
        'device': str(predictor.device) if predictor else 'unknown',
        'metadata': predictor.model_metadata if predictor else {}
    }

@app.get("/api/v2/stats")
async def get_system_stats():
    """Get system statistics"""
    cache_stats = {'size': 0, 'hits': 0, 'misses': 0}
    
    if redis_client:
        try:
            info = await asyncio.get_event_loop().run_in_executor(
                None, redis_client.info
            )
            cache_stats = {
                'size': info.get('used_memory', 0),
                'hits': info.get('keyspace_hits', 0),
                'misses': info.get('keyspace_misses', 0)
            }
        except:
            pass
    
    return {
        'uptime': time.time() - app_start_time,
        'active_predictions': active_predictions,
        'cache_stats': cache_stats,
        'rate_limit_entries': len(rate_limit_store),
        'model_loaded': predictor is not None and predictor.model is not None
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            'error': exc.detail,
            'timestamp': datetime.now().isoformat(),
            'request_id': generate_request_id()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            'error': 'Internal server error',
            'timestamp': datetime.now().isoformat(),
            'request_id': generate_request_id()
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "production_app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )