import asyncio
import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import json
import hashlib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import torch
from torchvision import transforms
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import aiofiles
import redis
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import UUID
import uuid
from enum import Enum
import time
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Enums
class ProcessingStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CACHED = "cached"

class ImageQuality(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    UNUSABLE = "unusable"

class ValidationResult(Enum):
    VALID = "valid"
    INVALID_FORMAT = "invalid_format"
    INVALID_SIZE = "invalid_size"
    INVALID_CONTENT = "invalid_content"
    CORRUPTED = "corrupted"

# Data models
@dataclass
class ImageMetadata:
    """Comprehensive image metadata"""
    filename: str
    file_size: int
    dimensions: Tuple[int, int]
    format: str
    mode: str
    has_exif: bool
    creation_time: Optional[datetime] = None
    camera_info: Dict[str, Any] = field(default_factory=dict)
    location_info: Dict[str, Any] = field(default_factory=dict)
    hash_md5: str = ""
    hash_sha256: str = ""

@dataclass
class ImageQualityMetrics:
    """Image quality assessment metrics"""
    sharpness: float
    brightness: float
    contrast: float
    saturation: float
    noise_level: float
    blur_detection: float
    exposure_quality: float
    color_balance: float
    overall_quality: ImageQuality
    quality_score: float
    recommendations: List[str] = field(default_factory=list)

@dataclass
class ProcessingJob:
    """Processing job definition"""
    job_id: str
    image_path: str
    options: Dict[str, Any]
    status: ProcessingStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    priority: int = 5  # 1-10, higher is more priority

@dataclass
class ValidationReport:
    """Image validation report"""
    is_valid: bool
    validation_result: ValidationResult
    issues: List[str]
    warnings: List[str]
    metadata: ImageMetadata
    quality_metrics: ImageQualityMetrics
    processing_recommendations: List[str]

# Database models
Base = declarative_base()

class ProcessingRecord(Base):
    __tablename__ = 'processing_records'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(String(255), unique=True, nullable=False)
    image_hash = Column(String(64), nullable=False)
    status = Column(String(50), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    processing_time = Column(Float)
    error_message = Column(Text)
    result_data = Column(Text)  # JSON
    metadata = Column(Text)  # JSON
    cache_key = Column(String(255))
    priority = Column(Integer, default=5)

class ImageRecord(Base):
    __tablename__ = 'image_records'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(255), nullable=False)
    file_size = Column(Integer)
    dimensions_width = Column(Integer)
    dimensions_height = Column(Integer)
    format = Column(String(50))
    hash_md5 = Column(String(32), unique=True)
    hash_sha256 = Column(String(64), unique=True)
    quality_score = Column(Float)
    is_valid = Column(Boolean)
    created_at = Column(DateTime, default=datetime.utcnow)
    metadata = Column(Text)  # JSON

# Configuration
class PipelineConfig:
    # Database
    DATABASE_URL = "postgresql://user:password@localhost/car_assessment"
    
    # Redis
    REDIS_URL = "redis://localhost:6379"
    CACHE_TTL = 3600  # 1 hour
    
    # Processing
    MAX_CONCURRENT_JOBS = 10
    MAX_QUEUE_SIZE = 1000
    JOB_TIMEOUT = 300  # 5 minutes
    
    # Image validation
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    MIN_DIMENSIONS = (224, 224)
    MAX_DIMENSIONS = (4096, 4096)
    SUPPORTED_FORMATS = {'JPEG', 'PNG', 'WebP', 'TIFF'}
    
    # Quality thresholds
    MIN_QUALITY_SCORE = 0.3
    MIN_SHARPNESS = 0.4
    MAX_NOISE_LEVEL = 0.7
    
    # Enhancement
    ENABLE_AUTO_ENHANCEMENT = True
    ENHANCEMENT_STRENGTH = 1.2

class ProductionDataPipeline:
    """Production-grade data processing pipeline"""
    
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.redis_client: Optional[redis.Redis] = None
        self.db_engine = None
        self.db_session = None
        self.job_queue = asyncio.Queue(maxsize=self.config.MAX_QUEUE_SIZE)
        self.active_jobs: Dict[str, ProcessingJob] = {}
        self.thread_executor = ThreadPoolExecutor(max_workers=4)
        self.process_executor = ProcessPoolExecutor(max_workers=2)
        self.is_running = False
        
        # Image processing transforms
        self.base_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Quality assessment models (placeholder - would load real models)
        self.quality_model = None
        self.enhancement_model = None
    
    async def initialize(self):
        """Initialize pipeline components"""
        logger.info("Initializing production data pipeline")
        
        try:
            # Initialize Redis
            self.redis_client = redis.from_url(self.config.REDIS_URL, decode_responses=True)
            await asyncio.get_event_loop().run_in_executor(None, self.redis_client.ping)
            logger.info("Redis connection established")
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
            self.redis_client = None
        
        try:
            # Initialize Database
            self.db_engine = create_engine(self.config.DATABASE_URL)
            Base.metadata.create_all(self.db_engine)
            Session = sessionmaker(bind=self.db_engine)
            self.db_session = Session()
            logger.info("Database connection established")
        except Exception as e:
            logger.warning(f"Database connection failed: {e}")
            self.db_engine = None
        
        # Start processing workers
        self.is_running = True
        asyncio.create_task(self._processing_worker())
        asyncio.create_task(self._cleanup_worker())
        
        logger.info("Production data pipeline initialized successfully")
    
    async def shutdown(self):
        """Shutdown pipeline gracefully"""
        logger.info("Shutting down production data pipeline")
        
        self.is_running = False
        
        # Wait for active jobs to complete
        while self.active_jobs:
            await asyncio.sleep(0.1)
        
        # Close connections
        if self.redis_client:
            self.redis_client.close()
        
        if self.db_session:
            self.db_session.close()
        
        # Shutdown executors
        self.thread_executor.shutdown(wait=True)
        self.process_executor.shutdown(wait=True)
        
        logger.info("Pipeline shutdown complete")
    
    def generate_image_hash(self, image_data: bytes) -> Tuple[str, str]:
        """Generate MD5 and SHA256 hashes for image data"""
        md5_hash = hashlib.md5(image_data).hexdigest()
        sha256_hash = hashlib.sha256(image_data).hexdigest()
        return md5_hash, sha256_hash
    
    def extract_image_metadata(self, image: Image.Image, filename: str, file_size: int) -> ImageMetadata:
        """Extract comprehensive image metadata"""
        # Generate hashes
        image_bytes = image.tobytes()
        md5_hash, sha256_hash = self.generate_image_hash(image_bytes)
        
        # Extract EXIF data
        exif_data = {}
        has_exif = False
        try:
            exif = image._getexif()
            if exif:
                has_exif = True
                # Extract relevant EXIF data
                exif_data = {k: v for k, v in exif.items() if isinstance(v, (str, int, float))}
        except:
            pass
        
        return ImageMetadata(
            filename=filename,
            file_size=file_size,
            dimensions=(image.width, image.height),
            format=image.format or 'Unknown',
            mode=image.mode,
            has_exif=has_exif,
            camera_info=exif_data,
            hash_md5=md5_hash,
            hash_sha256=sha256_hash
        )
    
    def assess_image_quality(self, image: Image.Image) -> ImageQualityMetrics:
        """Comprehensive image quality assessment"""
        # Convert to numpy array for analysis
        img_array = np.array(image)
        
        # Convert to grayscale for some metrics
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # Sharpness (Laplacian variance)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0
        sharpness = min(sharpness, 1.0)
        
        # Brightness
        brightness = np.mean(gray) / 255.0
        
        # Contrast (standard deviation)
        contrast = np.std(gray) / 255.0
        
        # Saturation (for color images)
        if len(img_array.shape) == 3:
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            saturation = np.mean(hsv[:, :, 1]) / 255.0
        else:
            saturation = 0.0
        
        # Noise level (using high-frequency content)
        noise_level = 1.0 - (cv2.Laplacian(gray, cv2.CV_64F).std() / 255.0)
        noise_level = max(0.0, min(noise_level, 1.0))
        
        # Blur detection (using gradient magnitude)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        blur_detection = np.mean(np.sqrt(grad_x**2 + grad_y**2)) / 255.0
        
        # Exposure quality (histogram analysis)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_norm = hist / hist.sum()
        
        # Check for over/under exposure
        overexposed = hist_norm[-10:].sum()  # Last 10 bins
        underexposed = hist_norm[:10].sum()   # First 10 bins
        exposure_quality = 1.0 - max(overexposed, underexposed)
        
        # Color balance (for color images)
        if len(img_array.shape) == 3:
            r_mean = np.mean(img_array[:, :, 0])
            g_mean = np.mean(img_array[:, :, 1])
            b_mean = np.mean(img_array[:, :, 2])
            
            # Calculate color balance as inverse of color cast
            color_balance = 1.0 - (np.std([r_mean, g_mean, b_mean]) / 255.0)
        else:
            color_balance = 1.0
        
        # Calculate overall quality score
        weights = {
            'sharpness': 0.25,
            'brightness': 0.15,
            'contrast': 0.20,
            'saturation': 0.10,
            'noise_level': 0.15,
            'exposure_quality': 0.15
        }
        
        quality_score = (
            weights['sharpness'] * sharpness +
            weights['brightness'] * (1.0 - abs(brightness - 0.5) * 2) +  # Optimal brightness around 0.5
            weights['contrast'] * contrast +
            weights['saturation'] * saturation +
            weights['noise_level'] * (1.0 - noise_level) +
            weights['exposure_quality'] * exposure_quality
        )
        
        # Determine quality level
        if quality_score >= 0.8:
            overall_quality = ImageQuality.EXCELLENT
        elif quality_score >= 0.6:
            overall_quality = ImageQuality.GOOD
        elif quality_score >= 0.4:
            overall_quality = ImageQuality.FAIR
        elif quality_score >= 0.2:
            overall_quality = ImageQuality.POOR
        else:
            overall_quality = ImageQuality.UNUSABLE
        
        # Generate recommendations
        recommendations = []
        if sharpness < 0.3:
            recommendations.append("Image appears blurry - consider retaking with better focus")
        if brightness < 0.2:
            recommendations.append("Image is too dark - increase lighting or exposure")
        elif brightness > 0.8:
            recommendations.append("Image is too bright - reduce lighting or exposure")
        if contrast < 0.3:
            recommendations.append("Low contrast - consider adjusting lighting conditions")
        if noise_level > 0.7:
            recommendations.append("High noise level detected - use lower ISO or better lighting")
        if saturation < 0.2 and len(img_array.shape) == 3:
            recommendations.append("Low color saturation - check camera settings")
        
        return ImageQualityMetrics(
            sharpness=sharpness,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            noise_level=noise_level,
            blur_detection=blur_detection,
            exposure_quality=exposure_quality,
            color_balance=color_balance,
            overall_quality=overall_quality,
            quality_score=quality_score,
            recommendations=recommendations
        )
    
    def validate_image(self, image_data: bytes, filename: str) -> ValidationReport:
        """Comprehensive image validation"""
        issues = []
        warnings = []
        processing_recommendations = []
        
        # Check file size
        if len(image_data) > self.config.MAX_FILE_SIZE:
            issues.append(f"File size ({len(image_data)} bytes) exceeds maximum ({self.config.MAX_FILE_SIZE} bytes)")
            return ValidationReport(
                is_valid=False,
                validation_result=ValidationResult.INVALID_SIZE,
                issues=issues,
                warnings=warnings,
                metadata=None,
                quality_metrics=None,
                processing_recommendations=processing_recommendations
            )
        
        try:
            # Try to open and validate image
            image = Image.open(io.BytesIO(image_data))
            
            # Check format
            if image.format not in self.config.SUPPORTED_FORMATS:
                issues.append(f"Unsupported format: {image.format}")
                return ValidationReport(
                    is_valid=False,
                    validation_result=ValidationResult.INVALID_FORMAT,
                    issues=issues,
                    warnings=warnings,
                    metadata=None,
                    quality_metrics=None,
                    processing_recommendations=processing_recommendations
                )
            
            # Check dimensions
            width, height = image.size
            min_w, min_h = self.config.MIN_DIMENSIONS
            max_w, max_h = self.config.MAX_DIMENSIONS
            
            if width < min_w or height < min_h:
                issues.append(f"Image too small: {width}x{height}, minimum: {min_w}x{min_h}")
            
            if width > max_w or height > max_h:
                warnings.append(f"Large image: {width}x{height}, will be resized")
                processing_recommendations.append("resize_image")
            
            # Extract metadata
            metadata = self.extract_image_metadata(image, filename, len(image_data))
            
            # Assess quality
            quality_metrics = self.assess_image_quality(image)
            
            # Check quality thresholds
            if quality_metrics.quality_score < self.config.MIN_QUALITY_SCORE:
                warnings.append(f"Low quality score: {quality_metrics.quality_score:.2f}")
                processing_recommendations.append("enhance_image")
            
            if quality_metrics.sharpness < self.config.MIN_SHARPNESS:
                warnings.append("Image appears blurry")
                processing_recommendations.append("sharpen_image")
            
            if quality_metrics.noise_level > self.config.MAX_NOISE_LEVEL:
                warnings.append("High noise level detected")
                processing_recommendations.append("denoise_image")
            
            # Determine if valid
            is_valid = len(issues) == 0
            validation_result = ValidationResult.VALID if is_valid else ValidationResult.INVALID_CONTENT
            
            return ValidationReport(
                is_valid=is_valid,
                validation_result=validation_result,
                issues=issues,
                warnings=warnings,
                metadata=metadata,
                quality_metrics=quality_metrics,
                processing_recommendations=processing_recommendations
            )
            
        except Exception as e:
            issues.append(f"Failed to process image: {str(e)}")
            return ValidationReport(
                is_valid=False,
                validation_result=ValidationResult.CORRUPTED,
                issues=issues,
                warnings=warnings,
                metadata=None,
                quality_metrics=None,
                processing_recommendations=processing_recommendations
            )
    
    def enhance_image(self, image: Image.Image, recommendations: List[str]) -> Image.Image:
        """Apply image enhancements based on recommendations"""
        enhanced = image.copy()
        
        try:
            if "enhance_image" in recommendations:
                # Auto-enhance brightness and contrast
                enhancer = ImageEnhance.Brightness(enhanced)
                enhanced = enhancer.enhance(self.config.ENHANCEMENT_STRENGTH)
                
                enhancer = ImageEnhance.Contrast(enhanced)
                enhanced = enhancer.enhance(self.config.ENHANCEMENT_STRENGTH)
            
            if "sharpen_image" in recommendations:
                # Apply sharpening filter
                enhanced = enhanced.filter(ImageFilter.SHARPEN)
            
            if "denoise_image" in recommendations:
                # Apply noise reduction (simple blur)
                enhanced = enhanced.filter(ImageFilter.SMOOTH)
            
            if "resize_image" in recommendations:
                # Resize if too large
                max_w, max_h = self.config.MAX_DIMENSIONS
                if enhanced.width > max_w or enhanced.height > max_h:
                    enhanced.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            
            logger.info(f"Applied enhancements: {recommendations}")
            return enhanced
            
        except Exception as e:
            logger.warning(f"Enhancement failed: {e}")
            return image
    
    async def process_image_async(self, 
                                image_data: bytes, 
                                filename: str, 
                                options: Dict[str, Any]) -> Dict[str, Any]:
        """Process image asynchronously"""
        start_time = time.time()
        
        # Generate cache key
        cache_key = self._generate_cache_key(image_data, options)
        
        # Check cache first
        if self.redis_client:
            try:
                cached_result = await asyncio.get_event_loop().run_in_executor(
                    None, self.redis_client.get, cache_key
                )
                if cached_result:
                    logger.info(f"Cache hit for {filename}")
                    return json.loads(cached_result)
            except Exception as e:
                logger.warning(f"Cache check failed: {e}")
        
        # Validate image
        validation_report = await asyncio.get_event_loop().run_in_executor(
            None, self.validate_image, image_data, filename
        )
        
        if not validation_report.is_valid:
            result = {
                'success': False,
                'error': 'Validation failed',
                'issues': validation_report.issues,
                'validation_result': validation_report.validation_result.value
            }
            return result
        
        try:
            # Load and process image
            image = Image.open(io.BytesIO(image_data))
            
            # Apply enhancements if enabled
            if options.get('enhance_image', False) and self.config.ENABLE_AUTO_ENHANCEMENT:
                image = await asyncio.get_event_loop().run_in_executor(
                    None, self.enhance_image, image, validation_report.processing_recommendations
                )
            
            # Convert to tensor for model processing
            image_tensor = self.base_transform(image).unsqueeze(0)
            
            # Store image record in database
            if self.db_session:
                try:
                    image_record = ImageRecord(
                        filename=filename,
                        file_size=len(image_data),
                        dimensions_width=image.width,
                        dimensions_height=image.height,
                        format=image.format,
                        hash_md5=validation_report.metadata.hash_md5,
                        hash_sha256=validation_report.metadata.hash_sha256,
                        quality_score=validation_report.quality_metrics.quality_score,
                        is_valid=True,
                        metadata=json.dumps({
                            'quality_metrics': validation_report.quality_metrics.__dict__,
                            'processing_recommendations': validation_report.processing_recommendations,
                            'warnings': validation_report.warnings
                        })
                    )
                    self.db_session.add(image_record)
                    self.db_session.commit()
                except Exception as e:
                    logger.warning(f"Failed to store image record: {e}")
                    self.db_session.rollback()
            
            # Prepare result
            processing_time = time.time() - start_time
            
            result = {
                'success': True,
                'image_tensor': image_tensor,
                'metadata': validation_report.metadata.__dict__,
                'quality_metrics': validation_report.quality_metrics.__dict__,
                'processing_recommendations': validation_report.processing_recommendations,
                'warnings': validation_report.warnings,
                'processing_time': processing_time,
                'enhanced': options.get('enhance_image', False) and len(validation_report.processing_recommendations) > 0
            }
            
            # Cache result (excluding tensor)
            if self.redis_client:
                try:
                    cache_data = {k: v for k, v in result.items() if k != 'image_tensor'}
                    await asyncio.get_event_loop().run_in_executor(
                        None, 
                        self.redis_client.setex, 
                        cache_key, 
                        self.config.CACHE_TTL, 
                        json.dumps(cache_data, default=str)
                    )
                except Exception as e:
                    logger.warning(f"Cache store failed: {e}")
            
            return result
            
        except Exception as e:
            logger.error(f"Image processing failed for {filename}: {e}")
            return {
                'success': False,
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def _generate_cache_key(self, image_data: bytes, options: Dict[str, Any]) -> str:
        """Generate cache key for image and options"""
        image_hash = hashlib.md5(image_data).hexdigest()
        options_hash = hashlib.md5(json.dumps(options, sort_keys=True).encode()).hexdigest()
        return f"pipeline:{image_hash}:{options_hash}"
    
    async def submit_job(self, 
                        image_data: bytes, 
                        filename: str, 
                        options: Dict[str, Any],
                        priority: int = 5) -> str:
        """Submit processing job to queue"""
        job_id = str(uuid.uuid4())
        
        # Create temporary file for processing
        temp_path = f"/tmp/{job_id}_{filename}"
        async with aiofiles.open(temp_path, 'wb') as f:
            await f.write(image_data)
        
        job = ProcessingJob(
            job_id=job_id,
            image_path=temp_path,
            options=options,
            status=ProcessingStatus.PENDING,
            created_at=datetime.now(),
            priority=priority
        )
        
        # Store in database
        if self.db_session:
            try:
                record = ProcessingRecord(
                    job_id=job_id,
                    image_hash=hashlib.md5(image_data).hexdigest(),
                    status=ProcessingStatus.PENDING.value,
                    priority=priority,
                    metadata=json.dumps(options)
                )
                self.db_session.add(record)
                self.db_session.commit()
            except Exception as e:
                logger.warning(f"Failed to store processing record: {e}")
                self.db_session.rollback()
        
        # Add to queue
        await self.job_queue.put(job)
        logger.info(f"Job {job_id} submitted for processing")
        
        return job_id
    
    async def get_job_status(self, job_id: str) -> Optional[ProcessingJob]:
        """Get job status"""
        # Check active jobs first
        if job_id in self.active_jobs:
            return self.active_jobs[job_id]
        
        # Check database
        if self.db_session:
            try:
                record = self.db_session.query(ProcessingRecord).filter_by(job_id=job_id).first()
                if record:
                    return ProcessingJob(
                        job_id=record.job_id,
                        image_path="",
                        options=json.loads(record.metadata or "{}"),
                        status=ProcessingStatus(record.status),
                        created_at=record.created_at,
                        started_at=record.started_at,
                        completed_at=record.completed_at,
                        error_message=record.error_message,
                        result=json.loads(record.result_data or "{}") if record.result_data else None
                    )
            except Exception as e:
                logger.warning(f"Failed to get job status: {e}")
        
        return None
    
    async def _processing_worker(self):
        """Background worker for processing jobs"""
        logger.info("Processing worker started")
        
        while self.is_running:
            try:
                # Get job from queue with timeout
                job = await asyncio.wait_for(self.job_queue.get(), timeout=1.0)
                
                # Check if we're at capacity
                if len(self.active_jobs) >= self.config.MAX_CONCURRENT_JOBS:
                    # Put job back and wait
                    await self.job_queue.put(job)
                    await asyncio.sleep(0.1)
                    continue
                
                # Start processing
                self.active_jobs[job.job_id] = job
                asyncio.create_task(self._process_job(job))
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Processing worker error: {e}")
                await asyncio.sleep(1.0)
    
    async def _process_job(self, job: ProcessingJob):
        """Process individual job"""
        job.status = ProcessingStatus.PROCESSING
        job.started_at = datetime.now()
        
        try:
            # Read image data
            async with aiofiles.open(job.image_path, 'rb') as f:
                image_data = await f.read()
            
            # Process image
            result = await self.process_image_async(
                image_data, 
                Path(job.image_path).name, 
                job.options
            )
            
            job.result = result
            job.status = ProcessingStatus.COMPLETED
            job.completed_at = datetime.now()
            
            logger.info(f"Job {job.job_id} completed successfully")
            
        except Exception as e:
            job.error_message = str(e)
            job.status = ProcessingStatus.FAILED
            job.completed_at = datetime.now()
            
            logger.error(f"Job {job.job_id} failed: {e}")
        
        finally:
            # Update database
            if self.db_session:
                try:
                    record = self.db_session.query(ProcessingRecord).filter_by(job_id=job.job_id).first()
                    if record:
                        record.status = job.status.value
                        record.started_at = job.started_at
                        record.completed_at = job.completed_at
                        record.error_message = job.error_message
                        record.result_data = json.dumps(job.result, default=str) if job.result else None
                        record.processing_time = (job.completed_at - job.started_at).total_seconds() if job.completed_at and job.started_at else None
                        self.db_session.commit()
                except Exception as e:
                    logger.warning(f"Failed to update job record: {e}")
                    self.db_session.rollback()
            
            # Clean up
            try:
                Path(job.image_path).unlink(missing_ok=True)
            except:
                pass
            
            # Remove from active jobs
            self.active_jobs.pop(job.job_id, None)
    
    async def _cleanup_worker(self):
        """Background worker for cleanup tasks"""
        logger.info("Cleanup worker started")
        
        while self.is_running:
            try:
                # Clean up old records
                if self.db_session:
                    cutoff_time = datetime.now() - timedelta(days=7)
                    self.db_session.query(ProcessingRecord).filter(
                        ProcessingRecord.created_at < cutoff_time
                    ).delete()
                    self.db_session.commit()
                
                # Clean up cache
                if self.redis_client:
                    # This would implement cache cleanup logic
                    pass
                
                # Sleep for an hour
                await asyncio.sleep(3600)
                
            except Exception as e:
                logger.error(f"Cleanup worker error: {e}")
                await asyncio.sleep(300)  # Sleep 5 minutes on error
    
    async def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        stats = {
            'active_jobs': len(self.active_jobs),
            'queue_size': self.job_queue.qsize(),
            'is_running': self.is_running,
            'max_concurrent_jobs': self.config.MAX_CONCURRENT_JOBS
        }
        
        if self.db_session:
            try:
                # Get job counts by status
                for status in ProcessingStatus:
                    count = self.db_session.query(ProcessingRecord).filter_by(status=status.value).count()
                    stats[f'{status.value}_jobs'] = count
                
                # Get processing times
                recent_jobs = self.db_session.query(ProcessingRecord).filter(
                    ProcessingRecord.completed_at > datetime.now() - timedelta(hours=24),
                    ProcessingRecord.processing_time.isnot(None)
                ).all()
                
                if recent_jobs:
                    processing_times = [job.processing_time for job in recent_jobs]
                    stats['avg_processing_time'] = sum(processing_times) / len(processing_times)
                    stats['max_processing_time'] = max(processing_times)
                    stats['min_processing_time'] = min(processing_times)
                
            except Exception as e:
                logger.warning(f"Failed to get database stats: {e}")
        
        return stats

# Factory function
def create_production_pipeline(config: PipelineConfig = None) -> ProductionDataPipeline:
    """Create and initialize production data pipeline"""
    return ProductionDataPipeline(config)

# Example usage
if __name__ == "__main__":
    async def main():
        pipeline = create_production_pipeline()
        await pipeline.initialize()
        
        # Example processing
        with open("example_car.jpg", "rb") as f:
            image_data = f.read()
        
        result = await pipeline.process_image_async(
            image_data, 
            "example_car.jpg", 
            {'enhance_image': True, 'detailed_analysis': True}
        )
        
        print(f"Processing result: {result['success']}")
        if result['success']:
            print(f"Quality score: {result['quality_metrics']['quality_score']:.3f}")
        
        await pipeline.shutdown()
    
    asyncio.run(main())