import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from transformers import ViTModel, ViTConfig
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import cv2
from PIL import Image
import logging
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DamageType(Enum):
    """Enumeration of damage types"""
    SCRATCH = "scratch"
    DENT = "dent"
    RUST = "rust"
    CRACK = "crack"
    PAINT_CHIP = "paint_chip"
    COLLISION = "collision"
    WEAR = "wear"
    NONE = "none"

class ConditionLevel(Enum):
    """Enumeration of condition levels"""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    CRITICAL = "critical"

@dataclass
class PredictionResult:
    """Structured prediction result"""
    damage_types: List[DamageType]
    damage_confidence: Dict[str, float]
    cleanliness_score: float
    paint_condition: ConditionLevel
    body_condition: ConditionLevel
    overall_condition: ConditionLevel
    confidence_score: float
    uncertainty_score: float
    processing_time: float
    metadata: Dict

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for feature fusion"""
    
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        # Generate Q, K, V
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention computation
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        return self.output_proj(context)

class AdvancedFeatureExtractor(nn.Module):
    """Advanced feature extraction with multiple backbones"""
    
    def __init__(self, backbone: str = 'efficientnet_b7', pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        
        if backbone == 'efficientnet_b7':
            self.backbone = models.efficientnet_b7(pretrained=pretrained)
            self.feature_dim = 2560
            self.backbone.classifier = nn.Identity()
        elif backbone == 'resnet152':
            self.backbone = models.resnet152(pretrained=pretrained)
            self.feature_dim = 2048
            self.backbone.fc = nn.Identity()
        elif backbone == 'vit_large':
            config = ViTConfig.from_pretrained('google/vit-large-patch16-224')
            self.backbone = ViTModel.from_pretrained('google/vit-large-patch16-224')
            self.feature_dim = config.hidden_size
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Freeze early layers for transfer learning
        self._freeze_early_layers()
        
        # Feature fusion layers
        self.feature_fusion = nn.Sequential(
            nn.Linear(self.feature_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Multi-head attention for feature refinement
        self.attention = MultiHeadAttention(512, num_heads=8)
        
    def _freeze_early_layers(self):
        """Freeze early layers for transfer learning"""
        if self.backbone_name in ['efficientnet_b7', 'resnet152']:
            # Freeze first few layers
            for i, (name, param) in enumerate(self.backbone.named_parameters()):
                if i < 50:  # Freeze first 50 parameters
                    param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == 'vit_large':
            outputs = self.backbone(x)
            features = outputs.last_hidden_state[:, 0]  # CLS token
        else:
            features = self.backbone(x)
        
        # Feature fusion
        fused_features = self.feature_fusion(features)
        
        # Apply attention (reshape for attention mechanism)
        fused_features = fused_features.unsqueeze(1)  # Add sequence dimension
        attended_features = self.attention(fused_features)
        attended_features = attended_features.squeeze(1)  # Remove sequence dimension
        
        return attended_features

class TaskSpecificHead(nn.Module):
    """Task-specific prediction head with uncertainty quantification"""
    
    def __init__(self, input_dim: int, output_dim: int, task_type: str = 'classification'):
        super().__init__()
        self.task_type = task_type
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim)
        )
        
        # Uncertainty quantification branch
        self.uncertainty_head = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()  # Output uncertainty score [0, 1]
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        predictions = self.head(x)
        uncertainty = self.uncertainty_head(x)
        
        if self.task_type == 'classification':
            predictions = F.softmax(predictions, dim=-1)
        elif self.task_type == 'regression':
            predictions = torch.sigmoid(predictions)  # Normalize to [0, 1]
        
        return predictions, uncertainty

class ProductionCarConditionModel(nn.Module):
    """Production-grade car condition assessment model"""
    
    def __init__(self, backbone: str = 'efficientnet_b7', num_damage_types: int = 8):
        super().__init__()
        self.backbone = backbone
        self.num_damage_types = num_damage_types
        
        # Feature extractor
        self.feature_extractor = AdvancedFeatureExtractor(backbone)
        feature_dim = 512  # Output from feature fusion
        
        # Task-specific heads
        self.damage_detection_head = TaskSpecificHead(
            feature_dim, num_damage_types, 'classification'
        )
        self.cleanliness_head = TaskSpecificHead(
            feature_dim, 1, 'regression'
        )
        self.paint_condition_head = TaskSpecificHead(
            feature_dim, 5, 'classification'  # 5 condition levels
        )
        self.body_condition_head = TaskSpecificHead(
            feature_dim, 5, 'classification'
        )
        self.overall_condition_head = TaskSpecificHead(
            feature_dim, 5, 'classification'
        )
        
        # Model metadata
        self.damage_types = [e.value for e in DamageType]
        self.condition_levels = [e.value for e in ConditionLevel]
        
    def forward(self, x: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        # Extract features
        features = self.feature_extractor(x)
        
        # Get predictions from all heads
        damage_pred, damage_unc = self.damage_detection_head(features)
        cleanliness_pred, cleanliness_unc = self.cleanliness_head(features)
        paint_pred, paint_unc = self.paint_condition_head(features)
        body_pred, body_unc = self.body_condition_head(features)
        overall_pred, overall_unc = self.overall_condition_head(features)
        
        return {
            'damage': (damage_pred, damage_unc),
            'cleanliness': (cleanliness_pred, cleanliness_unc),
            'paint_condition': (paint_pred, paint_unc),
            'body_condition': (body_pred, body_unc),
            'overall_condition': (overall_pred, overall_unc)
        }

class AdvancedImageProcessor:
    """Advanced image preprocessing and quality assessment"""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        
        # Standard preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Advanced preprocessing for quality enhancement
        self.enhancement_pipeline = [
            self._denoise_image,
            self._enhance_contrast,
            self._normalize_lighting
        ]
    
    def _denoise_image(self, image: np.ndarray) -> np.ndarray:
        """Apply non-local means denoising"""
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE for contrast enhancement"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def _normalize_lighting(self, image: np.ndarray) -> np.ndarray:
        """Normalize lighting conditions"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Apply histogram equalization to L channel
        lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
        
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def assess_image_quality(self, image: np.ndarray) -> Dict[str, float]:
        """Assess image quality metrics"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Blur detection using Laplacian variance
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Brightness assessment
        brightness = np.mean(gray)
        
        # Contrast assessment
        contrast = gray.std()
        
        # Noise assessment (using standard deviation in smooth regions)
        kernel = np.ones((5, 5), np.float32) / 25
        smooth = cv2.filter2D(gray, -1, kernel)
        noise_score = np.mean((gray - smooth) ** 2)
        
        return {
            'blur_score': float(blur_score),
            'brightness': float(brightness / 255.0),
            'contrast': float(contrast / 255.0),
            'noise_score': float(noise_score),
            'overall_quality': float((blur_score / 1000 + contrast / 255) / 2)
        }
    
    def process_image(self, image: Union[str, np.ndarray, Image.Image]) -> Tuple[torch.Tensor, Dict]:
        """Process image with quality assessment and enhancement"""
        # Load image if path provided
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                raise ValueError(f"Could not load image from {image}")
        elif isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Assess original quality
        quality_metrics = self.assess_image_quality(image)
        
        # Apply enhancement pipeline if quality is poor
        if quality_metrics['overall_quality'] < 0.5:
            for enhancement_func in self.enhancement_pipeline:
                image = enhancement_func(image)
        
        # Convert to PIL for torchvision transforms
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Apply standard preprocessing
        tensor = self.transform(pil_image)
        
        return tensor, quality_metrics

class ProductionCarPredictor:
    """Production-grade car condition predictor"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'auto'):
        self.device = self._setup_device(device)
        self.model = None
        self.processor = AdvancedImageProcessor()
        self.model_metadata = {}
        
        if model_path:
            self.load_model(model_path)
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup computation device"""
        if device == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        return torch.device(device)
    
    def load_model(self, model_path: str) -> None:
        """Load production model"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Initialize model
            self.model = ProductionCarConditionModel()
            
            # Load state dict
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model_metadata = checkpoint.get('metadata', {})
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Loaded production model from {model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict(self, image: Union[str, np.ndarray, Image.Image]) -> PredictionResult:
        """Make prediction on image"""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        import time
        start_time = time.time()
        
        try:
            # Process image
            tensor, quality_metrics = self.processor.process_image(image)
            tensor = tensor.unsqueeze(0).to(self.device)  # Add batch dimension
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(tensor)
            
            # Process outputs
            result = self._process_outputs(outputs, quality_metrics)
            result.processing_time = time.time() - start_time
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def _process_outputs(self, outputs: Dict, quality_metrics: Dict) -> PredictionResult:
        """Process model outputs into structured result"""
        # Extract predictions and uncertainties
        damage_pred, damage_unc = outputs['damage']
        cleanliness_pred, cleanliness_unc = outputs['cleanliness']
        paint_pred, paint_unc = outputs['paint_condition']
        body_pred, body_unc = outputs['body_condition']
        overall_pred, overall_unc = outputs['overall_condition']
        
        # Convert to numpy
        damage_pred = damage_pred.cpu().numpy()[0]
        cleanliness_pred = cleanliness_pred.cpu().numpy()[0][0]
        paint_pred = paint_pred.cpu().numpy()[0]
        body_pred = body_pred.cpu().numpy()[0]
        overall_pred = overall_pred.cpu().numpy()[0]
        
        # Process damage detection
        damage_threshold = 0.3
        detected_damages = []
        damage_confidence = {}
        
        for i, damage_type in enumerate(self.model.damage_types):
            confidence = float(damage_pred[i])
            damage_confidence[damage_type] = confidence
            if confidence > damage_threshold:
                detected_damages.append(DamageType(damage_type))
        
        # Process condition predictions
        paint_condition = ConditionLevel(self.model.condition_levels[np.argmax(paint_pred)])
        body_condition = ConditionLevel(self.model.condition_levels[np.argmax(body_pred)])
        overall_condition = ConditionLevel(self.model.condition_levels[np.argmax(overall_pred)])
        
        # Calculate overall confidence and uncertainty
        all_uncertainties = [
            damage_unc.cpu().numpy()[0][0],
            cleanliness_unc.cpu().numpy()[0][0],
            paint_unc.cpu().numpy()[0][0],
            body_unc.cpu().numpy()[0][0],
            overall_unc.cpu().numpy()[0][0]
        ]
        
        uncertainty_score = float(np.mean(all_uncertainties))
        confidence_score = 1.0 - uncertainty_score
        
        return PredictionResult(
            damage_types=detected_damages,
            damage_confidence=damage_confidence,
            cleanliness_score=float(cleanliness_pred),
            paint_condition=paint_condition,
            body_condition=body_condition,
            overall_condition=overall_condition,
            confidence_score=confidence_score,
            uncertainty_score=uncertainty_score,
            processing_time=0.0,  # Will be set by caller
            metadata={
                'image_quality': quality_metrics,
                'model_info': self.model_metadata,
                'device': str(self.device)
            }
        )
    
    def batch_predict(self, images: List[Union[str, np.ndarray, Image.Image]]) -> List[PredictionResult]:
        """Batch prediction for multiple images"""
        results = []
        for image in images:
            try:
                result = self.predict(image)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process image: {e}")
                # Create error result
                error_result = PredictionResult(
                    damage_types=[],
                    damage_confidence={},
                    cleanliness_score=0.0,
                    paint_condition=ConditionLevel.POOR,
                    body_condition=ConditionLevel.POOR,
                    overall_condition=ConditionLevel.POOR,
                    confidence_score=0.0,
                    uncertainty_score=1.0,
                    processing_time=0.0,
                    metadata={'error': str(e)}
                )
                results.append(error_result)
        
        return results

# Example usage and testing
if __name__ == "__main__":
    # Initialize predictor
    predictor = ProductionCarPredictor()
    
    # Create a dummy model for testing (in production, load real trained model)
    model = ProductionCarConditionModel()
    predictor.model = model.to(predictor.device)
    predictor.model.eval()
    
    # Test with dummy image
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    try:
        result = predictor.predict(dummy_image)
        print(f"Prediction completed in {result.processing_time:.3f}s")
        print(f"Overall condition: {result.overall_condition.value}")
        print(f"Confidence: {result.confidence_score:.3f}")
        print(f"Detected damages: {[d.value for d in result.damage_types]}")
    except Exception as e:
        print(f"Test failed: {e}")