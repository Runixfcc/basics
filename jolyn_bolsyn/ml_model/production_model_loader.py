import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
from torchvision import models, transforms
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Tuple
import json
import yaml
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import pickle
from datetime import datetime
import numpy as np
from PIL import Image
import warnings
from contextlib import contextmanager
import sys
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelType(Enum):
    """Supported model types"""
    RESNET = "resnet"
    EFFICIENTNET = "efficientnet"
    VIT = "vision_transformer"
    CUSTOM = "custom"
    ENSEMBLE = "ensemble"

class ModelPrecision(Enum):
    """Model precision types"""
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"

@dataclass
class ModelConfig:
    """Model configuration"""
    name: str
    type: ModelType
    architecture: str
    num_classes: int
    input_size: Tuple[int, int, int] = (3, 224, 224)
    pretrained: bool = True
    precision: ModelPrecision = ModelPrecision.FP32
    device: str = "auto"
    batch_size: int = 1
    
    # Model-specific parameters
    dropout_rate: float = 0.2
    use_attention: bool = True
    feature_extraction: bool = False
    
    # Paths
    weights_path: Optional[str] = None
    config_path: Optional[str] = None
    
    # Preprocessing
    normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    
    # Performance
    enable_jit: bool = False
    enable_tensorrt: bool = False
    
    # Metadata
    version: str = "1.0.0"
    description: str = ""
    created_at: Optional[datetime] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()

class ModelLoadError(Exception):
    """Custom exception for model loading errors"""
    pass

class ModelValidationError(Exception):
    """Custom exception for model validation errors"""
    pass

class ProductionModelLoader:
    """Production-grade model loader with comprehensive features"""
    
    def __init__(self, cache_dir: str = "./model_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        self.loaded_models: Dict[str, torch.nn.Module] = {}
        self.model_configs: Dict[str, ModelConfig] = {}
        self.model_metadata: Dict[str, Dict[str, Any]] = {}
        
        # Device detection
        self.device = self._detect_optimal_device()
        logger.info(f"Using device: {self.device}")
        
        # Model URLs for pretrained models
        self.model_urls = {
            "resnet50_car_condition": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
            "efficientnet_b0_car": "https://download.pytorch.org/models/efficientnet_b0_rwightman-3dd342df.pth",
            # Add more model URLs as needed
        }
        
        # Initialize transforms
        self._setup_transforms()
    
    def _detect_optimal_device(self) -> torch.device:
        """Detect the optimal device for model inference"""
        if torch.cuda.is_available():
            # Check CUDA memory
            device = torch.device("cuda")
            memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"CUDA available with {memory_gb:.1f}GB memory")
            return device
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            logger.info("Using MPS (Apple Silicon) acceleration")
            return torch.device("mps")
        else:
            logger.info("Using CPU")
            return torch.device("cpu")
    
    def _setup_transforms(self):
        """Setup image preprocessing transforms"""
        self.base_transforms = {
            'train': transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            'val': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            'test': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        }
    
    def create_model_config(self, 
                          name: str,
                          model_type: ModelType,
                          architecture: str,
                          num_classes: int,
                          **kwargs) -> ModelConfig:
        """Create a model configuration"""
        config = ModelConfig(
            name=name,
            type=model_type,
            architecture=architecture,
            num_classes=num_classes,
            **kwargs
        )
        
        self.model_configs[name] = config
        return config
    
    def save_config(self, config: ModelConfig, path: str):
        """Save model configuration to file"""
        config_dict = {
            'name': config.name,
            'type': config.type.value,
            'architecture': config.architecture,
            'num_classes': config.num_classes,
            'input_size': config.input_size,
            'pretrained': config.pretrained,
            'precision': config.precision.value,
            'device': config.device,
            'batch_size': config.batch_size,
            'dropout_rate': config.dropout_rate,
            'use_attention': config.use_attention,
            'feature_extraction': config.feature_extraction,
            'weights_path': config.weights_path,
            'normalize_mean': config.normalize_mean,
            'normalize_std': config.normalize_std,
            'enable_jit': config.enable_jit,
            'enable_tensorrt': config.enable_tensorrt,
            'version': config.version,
            'description': config.description,
            'created_at': config.created_at.isoformat() if config.created_at else None
        }
        
        with open(path, 'w') as f:
            if path.endswith('.yaml') or path.endswith('.yml'):
                yaml.dump(config_dict, f, default_flow_style=False)
            else:
                json.dump(config_dict, f, indent=2)
        
        logger.info(f"Config saved to {path}")
    
    def load_config(self, path: str) -> ModelConfig:
        """Load model configuration from file"""
        with open(path, 'r') as f:
            if path.endswith('.yaml') or path.endswith('.yml'):
                config_dict = yaml.safe_load(f)
            else:
                config_dict = json.load(f)
        
        # Convert string enums back to enum objects
        config_dict['type'] = ModelType(config_dict['type'])
        config_dict['precision'] = ModelPrecision(config_dict['precision'])
        
        # Convert datetime string back to datetime object
        if config_dict.get('created_at'):
            config_dict['created_at'] = datetime.fromisoformat(config_dict['created_at'])
        
        config = ModelConfig(**config_dict)
        self.model_configs[config.name] = config
        
        logger.info(f"Config loaded from {path}")
        return config
    
    def _create_resnet_model(self, config: ModelConfig) -> nn.Module:
        """Create ResNet model"""
        if config.architecture == "resnet18":
            model = models.resnet18(pretrained=config.pretrained)
        elif config.architecture == "resnet34":
            model = models.resnet34(pretrained=config.pretrained)
        elif config.architecture == "resnet50":
            model = models.resnet50(pretrained=config.pretrained)
        elif config.architecture == "resnet101":
            model = models.resnet101(pretrained=config.pretrained)
        elif config.architecture == "resnet152":
            model = models.resnet152(pretrained=config.pretrained)
        else:
            raise ModelLoadError(f"Unsupported ResNet architecture: {config.architecture}")
        
        # Modify final layer for custom number of classes
        if config.num_classes != 1000:
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(config.dropout_rate),
                nn.Linear(num_features, config.num_classes)
            )
        
        return model
    
    def _create_efficientnet_model(self, config: ModelConfig) -> nn.Module:
        """Create EfficientNet model"""
        try:
            from torchvision.models import efficientnet_b0, efficientnet_b1, efficientnet_b2
            
            if config.architecture == "efficientnet_b0":
                model = efficientnet_b0(pretrained=config.pretrained)
            elif config.architecture == "efficientnet_b1":
                model = efficientnet_b1(pretrained=config.pretrained)
            elif config.architecture == "efficientnet_b2":
                model = efficientnet_b2(pretrained=config.pretrained)
            else:
                raise ModelLoadError(f"Unsupported EfficientNet architecture: {config.architecture}")
            
            # Modify classifier for custom number of classes
            if config.num_classes != 1000:
                num_features = model.classifier[1].in_features
                model.classifier = nn.Sequential(
                    nn.Dropout(config.dropout_rate),
                    nn.Linear(num_features, config.num_classes)
                )
            
            return model
            
        except ImportError:
            raise ModelLoadError("EfficientNet not available in this PyTorch version")
    
    def _create_vit_model(self, config: ModelConfig) -> nn.Module:
        """Create Vision Transformer model"""
        try:
            from torchvision.models import vit_b_16, vit_b_32, vit_l_16
            
            if config.architecture == "vit_b_16":
                model = vit_b_16(pretrained=config.pretrained)
            elif config.architecture == "vit_b_32":
                model = vit_b_32(pretrained=config.pretrained)
            elif config.architecture == "vit_l_16":
                model = vit_l_16(pretrained=config.pretrained)
            else:
                raise ModelLoadError(f"Unsupported ViT architecture: {config.architecture}")
            
            # Modify head for custom number of classes
            if config.num_classes != 1000:
                model.heads.head = nn.Linear(model.heads.head.in_features, config.num_classes)
            
            return model
            
        except ImportError:
            raise ModelLoadError("Vision Transformer not available in this PyTorch version")
    
    def _create_custom_model(self, config: ModelConfig) -> nn.Module:
        """Create custom model architecture"""
        # Import the production car model
        try:
            from production_car_model import ProductionCarConditionModel
            model = ProductionCarConditionModel(
                num_classes=config.num_classes,
                dropout_rate=config.dropout_rate,
                use_attention=config.use_attention
            )
            return model
        except ImportError:
            logger.warning("Production car model not found, creating simple CNN")
            return self._create_simple_cnn(config)
    
    def _create_simple_cnn(self, config: ModelConfig) -> nn.Module:
        """Create a simple CNN as fallback"""
        class SimpleCNN(nn.Module):
            def __init__(self, num_classes, dropout_rate=0.2):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.AdaptiveAvgPool2d((7, 7))
                )
                self.classifier = nn.Sequential(
                    nn.Dropout(dropout_rate),
                    nn.Linear(256 * 7 * 7, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout_rate),
                    nn.Linear(512, num_classes)
                )
            
            def forward(self, x):
                x = self.features(x)
                x = torch.flatten(x, 1)
                x = self.classifier(x)
                return x
        
        return SimpleCNN(config.num_classes, config.dropout_rate)
    
    def create_model(self, config: ModelConfig) -> nn.Module:
        """Create model based on configuration"""
        logger.info(f"Creating model: {config.name} ({config.type.value}/{config.architecture})")
        
        try:
            if config.type == ModelType.RESNET:
                model = self._create_resnet_model(config)
            elif config.type == ModelType.EFFICIENTNET:
                model = self._create_efficientnet_model(config)
            elif config.type == ModelType.VIT:
                model = self._create_vit_model(config)
            elif config.type == ModelType.CUSTOM:
                model = self._create_custom_model(config)
            else:
                raise ModelLoadError(f"Unsupported model type: {config.type}")
            
            # Move to device
            device = torch.device(config.device) if config.device != "auto" else self.device
            model = model.to(device)
            
            # Apply precision settings
            if config.precision == ModelPrecision.FP16:
                model = model.half()
            
            # Enable JIT compilation if requested
            if config.enable_jit:
                try:
                    dummy_input = torch.randn(1, *config.input_size).to(device)
                    if config.precision == ModelPrecision.FP16:
                        dummy_input = dummy_input.half()
                    model = torch.jit.trace(model, dummy_input)
                    logger.info("JIT compilation enabled")
                except Exception as e:
                    logger.warning(f"JIT compilation failed: {e}")
            
            return model
            
        except Exception as e:
            logger.error(f"Failed to create model {config.name}: {e}")
            raise ModelLoadError(f"Model creation failed: {e}")
    
    def load_weights(self, model: nn.Module, weights_path: str, strict: bool = True) -> nn.Module:
        """Load model weights from file"""
        logger.info(f"Loading weights from {weights_path}")
        
        try:
            if not Path(weights_path).exists():
                raise FileNotFoundError(f"Weights file not found: {weights_path}")
            
            # Load checkpoint
            checkpoint = torch.load(weights_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if present (from DataParallel)
            if any(key.startswith('module.') for key in state_dict.keys()):
                state_dict = {key.replace('module.', ''): value for key, value in state_dict.items()}
            
            # Load state dict
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
            
            if missing_keys:
                logger.warning(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys: {unexpected_keys}")
            
            logger.info("Weights loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load weights: {e}")
            raise ModelLoadError(f"Weight loading failed: {e}")
    
    def download_pretrained_weights(self, model_name: str, cache_subdir: str = "pretrained") -> str:
        """Download pretrained weights"""
        if model_name not in self.model_urls:
            raise ModelLoadError(f"No URL available for model: {model_name}")
        
        cache_dir = self.cache_dir / cache_subdir
        cache_dir.mkdir(exist_ok=True)
        
        url = self.model_urls[model_name]
        filename = Path(url).name
        cache_path = cache_dir / filename
        
        if cache_path.exists():
            logger.info(f"Using cached weights: {cache_path}")
            return str(cache_path)
        
        logger.info(f"Downloading weights from {url}")
        try:
            state_dict = load_state_dict_from_url(url, progress=True)
            torch.save(state_dict, cache_path)
            logger.info(f"Weights cached to {cache_path}")
            return str(cache_path)
        except Exception as e:
            logger.error(f"Failed to download weights: {e}")
            raise ModelLoadError(f"Weight download failed: {e}")
    
    def validate_model(self, model: nn.Module, config: ModelConfig) -> bool:
        """Validate model architecture and functionality"""
        logger.info(f"Validating model: {config.name}")
        
        try:
            model.eval()
            
            # Test forward pass
            device = next(model.parameters()).device
            dummy_input = torch.randn(1, *config.input_size).to(device)
            
            if config.precision == ModelPrecision.FP16:
                dummy_input = dummy_input.half()
            
            with torch.no_grad():
                output = model(dummy_input)
            
            # Check output shape
            expected_shape = (1, config.num_classes)
            if output.shape != expected_shape:
                raise ModelValidationError(
                    f"Output shape mismatch: expected {expected_shape}, got {output.shape}"
                )
            
            # Check for NaN or Inf values
            if torch.isnan(output).any() or torch.isinf(output).any():
                raise ModelValidationError("Model output contains NaN or Inf values")
            
            logger.info("Model validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            raise ModelValidationError(f"Validation failed: {e}")
    
    def load_model(self, config: ModelConfig, validate: bool = True) -> nn.Module:
        """Load complete model with weights"""
        logger.info(f"Loading model: {config.name}")
        
        try:
            # Create model
            model = self.create_model(config)
            
            # Load weights if specified
            if config.weights_path:
                if Path(config.weights_path).exists():
                    model = self.load_weights(model, config.weights_path)
                else:
                    logger.warning(f"Weights file not found: {config.weights_path}")
                    if config.pretrained:
                        logger.info("Using pretrained weights instead")
            
            # Validate model
            if validate:
                self.validate_model(model, config)
            
            # Store model and metadata
            self.loaded_models[config.name] = model
            self.model_metadata[config.name] = {
                'config': config,
                'loaded_at': datetime.now(),
                'device': str(next(model.parameters()).device),
                'num_parameters': sum(p.numel() for p in model.parameters()),
                'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
            }
            
            logger.info(f"Model {config.name} loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model {config.name}: {e}")
            raise ModelLoadError(f"Model loading failed: {e}")
    
    def get_model(self, name: str) -> Optional[nn.Module]:
        """Get loaded model by name"""
        return self.loaded_models.get(name)
    
    def get_model_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get model metadata"""
        return self.model_metadata.get(name)
    
    def list_models(self) -> List[str]:
        """List all loaded models"""
        return list(self.loaded_models.keys())
    
    def unload_model(self, name: str):
        """Unload model from memory"""
        if name in self.loaded_models:
            del self.loaded_models[name]
            del self.model_metadata[name]
            logger.info(f"Model {name} unloaded")
    
    def get_transforms(self, config: ModelConfig, mode: str = 'test') -> transforms.Compose:
        """Get preprocessing transforms for model"""
        if mode not in self.base_transforms:
            mode = 'test'
        
        # Create custom transforms based on config
        transform_list = [
            transforms.Resize(config.input_size[1:]),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.normalize_mean, std=config.normalize_std)
        ]
        
        return transforms.Compose(transform_list)
    
    @contextmanager
    def model_inference_mode(self, model_name: str):
        """Context manager for model inference"""
        model = self.get_model(model_name)
        if model is None:
            raise ModelLoadError(f"Model {model_name} not loaded")
        
        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                yield model
        finally:
            model.train(was_training)
    
    def benchmark_model(self, model_name: str, num_iterations: int = 100) -> Dict[str, float]:
        """Benchmark model inference performance"""
        model = self.get_model(model_name)
        if model is None:
            raise ModelLoadError(f"Model {model_name} not loaded")
        
        config = self.model_metadata[model_name]['config']
        device = next(model.parameters()).device
        
        # Warmup
        dummy_input = torch.randn(1, *config.input_size).to(device)
        if config.precision == ModelPrecision.FP16:
            dummy_input = dummy_input.half()
        
        with self.model_inference_mode(model_name) as model:
            # Warmup runs
            for _ in range(10):
                _ = model(dummy_input)
            
            # Benchmark runs
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.time()
            for _ in range(num_iterations):
                _ = model(dummy_input)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.time()
        
        total_time = end_time - start_time
        avg_time = total_time / num_iterations
        throughput = 1.0 / avg_time
        
        return {
            'total_time': total_time,
            'average_time': avg_time,
            'throughput_fps': throughput,
            'iterations': num_iterations
        }

# Factory functions
def create_car_condition_config() -> ModelConfig:
    """Create configuration for car condition assessment model"""
    return ModelConfig(
        name="car_condition_model",
        type=ModelType.CUSTOM,
        architecture="production_car_model",
        num_classes=5,  # excellent, good, fair, poor, critical
        input_size=(3, 224, 224),
        pretrained=False,
        dropout_rate=0.3,
        use_attention=True,
        description="Production car condition assessment model"
    )

def create_resnet_config(architecture: str = "resnet50", num_classes: int = 5) -> ModelConfig:
    """Create ResNet configuration"""
    return ModelConfig(
        name=f"{architecture}_car_model",
        type=ModelType.RESNET,
        architecture=architecture,
        num_classes=num_classes,
        pretrained=True,
        description=f"ResNet-based car condition model ({architecture})"
    )

# Example usage
if __name__ == "__main__":
    # Initialize loader
    loader = ProductionModelLoader()
    
    # Create and load car condition model
    config = create_car_condition_config()
    config.weights_path = "../models/best_car_condition_model.pth"
    
    try:
        model = loader.load_model(config)
        print(f"Model loaded successfully: {config.name}")
        
        # Get model info
        info = loader.get_model_info(config.name)
        print(f"Model parameters: {info['num_parameters']:,}")
        print(f"Model size: {info['model_size_mb']:.2f} MB")
        
        # Benchmark model
        benchmark = loader.benchmark_model(config.name)
        print(f"Average inference time: {benchmark['average_time']*1000:.2f} ms")
        print(f"Throughput: {benchmark['throughput_fps']:.1f} FPS")
        
    except ModelLoadError as e:
        print(f"Failed to load model: {e}")
        
        # Fallback to ResNet
        print("Trying ResNet fallback...")
        resnet_config = create_resnet_config()
        try:
            model = loader.load_model(resnet_config)
            print(f"Fallback model loaded: {resnet_config.name}")
        except Exception as e:
            print(f"Fallback also failed: {e}")