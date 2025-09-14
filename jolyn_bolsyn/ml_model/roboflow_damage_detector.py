#!/usr/bin/env python3
"""
Roboflow Car Damage Detection Integration

This module integrates with Roboflow's car damage detection API to provide
enhanced damage analysis capabilities for the car condition assessment system.
"""

import os
import logging
from typing import Dict, List, Optional, Any, Tuple
from PIL import Image
import numpy as np

try:
    from inference_sdk import InferenceHTTPClient
    ROBOFLOW_AVAILABLE = True
except ImportError:
    ROBOFLOW_AVAILABLE = False
    logging.warning("Roboflow inference-sdk not available. Install with: pip install inference-sdk")


class RoboflowDamageDetector:
    """
    Roboflow-based car damage detection system.
    
    This class provides integration with Roboflow's pre-trained car damage detection model
    to enhance the accuracy of damage assessment in our car condition analysis system.
    """
    
    def __init__(self, api_key: str = "Avx3kjOXZvqSL8o0vqf0", 
                 api_url: str = "https://serverless.roboflow.com",
                 model_id: str = "car-damages-abjy0/1"):
        """
        Initialize the Roboflow damage detector.
        
        Args:
            api_key: Roboflow API key
            api_url: Roboflow API URL
            model_id: Model ID for car damage detection
        """
        self.api_key = api_key
        self.api_url = api_url
        self.model_id = model_id
        self.client = None
        self.available = False
        
        if ROBOFLOW_AVAILABLE:
            try:
                self.client = InferenceHTTPClient(
                    api_url=self.api_url,
                    api_key=self.api_key
                )
                self.available = True
                logging.info("✅ Roboflow damage detector initialized successfully")
            except Exception as e:
                logging.error(f"❌ Failed to initialize Roboflow client: {e}")
                self.available = False
        else:
            logging.warning("⚠️ Roboflow SDK not available")
    
    def is_available(self) -> bool:
        """Check if the Roboflow damage detector is available."""
        return self.available and self.client is not None
    
    def detect_damages(self, image: Image.Image, confidence_threshold: float = 0.5) -> Dict[str, Any]:
        """
        Detect car damages using Roboflow API.
        
        Args:
            image: PIL Image object
            confidence_threshold: Minimum confidence threshold for detections
            
        Returns:
            Dictionary containing damage detection results
        """
        if not self.is_available():
            return {
                'available': False,
                'error': 'Roboflow damage detector not available',
                'damages': [],
                'damage_count': 0,
                'damage_severity': 'unknown'
            }
        
        try:
            # Convert PIL image to format suitable for Roboflow
            # Save temporarily or convert to bytes
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                image.save(tmp_file.name, format='JPEG')
                
                # Make inference request
                result = self.client.infer(tmp_file.name, model_id=self.model_id)
                
                # Clean up temporary file
                os.unlink(tmp_file.name)
                
            # Process results
            return self._process_detection_results(result, confidence_threshold)
            
        except Exception as e:
            logging.error(f"Error during Roboflow damage detection: {e}")
            return {
                'available': True,
                'error': str(e),
                'damages': [],
                'damage_count': 0,
                'damage_severity': 'error'
            }
    
    def _process_detection_results(self, raw_result: Dict, confidence_threshold: float) -> Dict[str, Any]:
        """
        Process raw Roboflow detection results into structured format.
        
        Args:
            raw_result: Raw result from Roboflow API
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            Processed damage detection results
        """
        try:
            predictions = raw_result.get('predictions', [])
            
            # Filter predictions by confidence
            filtered_damages = [
                pred for pred in predictions 
                if pred.get('confidence', 0) >= confidence_threshold
            ]
            
            # Calculate damage metrics
            damage_count = len(filtered_damages)
            damage_types = set()
            total_confidence = 0
            damage_areas = []
            
            for damage in filtered_damages:
                damage_types.add(damage.get('class', 'unknown'))
                total_confidence += damage.get('confidence', 0)
                
                # Calculate damage area (if bounding box available)
                if 'width' in damage and 'height' in damage:
                    area = damage['width'] * damage['height']
                    damage_areas.append(area)
            
            # Determine damage severity
            avg_confidence = total_confidence / max(damage_count, 1)
            total_damage_area = sum(damage_areas)
            
            severity = self._calculate_damage_severity(
                damage_count, avg_confidence, total_damage_area, damage_types
            )
            
            return {
                'available': True,
                'damages': filtered_damages,
                'damage_count': damage_count,
                'damage_types': list(damage_types),
                'damage_severity': severity,
                'average_confidence': avg_confidence,
                'total_damage_area': total_damage_area,
                'raw_result': raw_result
            }
            
        except Exception as e:
            logging.error(f"Error processing Roboflow results: {e}")
            return {
                'available': True,
                'error': f'Processing error: {str(e)}',
                'damages': [],
                'damage_count': 0,
                'damage_severity': 'error'
            }
    
    def _calculate_damage_severity(self, damage_count: int, avg_confidence: float, 
                                 total_area: float, damage_types: set) -> str:
        """
        Calculate overall damage severity based on detection metrics.
        
        Args:
            damage_count: Number of detected damages
            avg_confidence: Average confidence of detections
            total_area: Total area of detected damages
            damage_types: Set of detected damage types
            
        Returns:
            Damage severity level
        """
        # Severity scoring based on multiple factors
        severity_score = 0
        
        # Factor 1: Number of damages
        if damage_count == 0:
            return 'none'
        elif damage_count <= 2:
            severity_score += 1
        elif damage_count <= 5:
            severity_score += 2
        else:
            severity_score += 3
        
        # Factor 2: Confidence level
        if avg_confidence >= 0.8:
            severity_score += 2
        elif avg_confidence >= 0.6:
            severity_score += 1
        
        # Factor 3: Damage area (normalized)
        if total_area > 50000:  # Large damage area
            severity_score += 2
        elif total_area > 10000:  # Medium damage area
            severity_score += 1
        
        # Factor 4: Variety of damage types
        if len(damage_types) >= 3:
            severity_score += 1
        
        # Map score to severity levels
        if severity_score <= 1:
            return 'minor'
        elif severity_score <= 3:
            return 'moderate'
        elif severity_score <= 5:
            return 'significant'
        else:
            return 'severe'
    
    def get_damage_recommendations(self, detection_result: Dict[str, Any]) -> List[str]:
        """
        Generate recommendations based on damage detection results.
        
        Args:
            detection_result: Result from detect_damages method
            
        Returns:
            List of recommendations
        """
        if not detection_result.get('available', False):
            return ["Damage detection service unavailable"]
        
        if detection_result.get('error'):
            return [f"Damage detection error: {detection_result['error']}"]
        
        recommendations = []
        damage_count = detection_result.get('damage_count', 0)
        severity = detection_result.get('damage_severity', 'unknown')
        damage_types = detection_result.get('damage_types', [])
        
        if damage_count == 0:
            recommendations.append("✅ No visible damages detected")
            recommendations.append("Regular maintenance recommended to keep vehicle in good condition")
        else:
            recommendations.append(f"🔍 Detected {damage_count} damage(s) with {severity} severity")
            
            if damage_types:
                recommendations.append(f"Damage types found: {', '.join(damage_types)}")
            
            # Severity-based recommendations
            if severity == 'minor':
                recommendations.append("Minor damages detected - consider cosmetic repairs")
                recommendations.append("Monitor for progression during regular inspections")
            elif severity == 'moderate':
                recommendations.append("Moderate damages require attention")
                recommendations.append("Schedule professional assessment and repair")
            elif severity == 'significant':
                recommendations.append("Significant damages detected - prompt repair recommended")
                recommendations.append("May affect vehicle safety and value")
            elif severity == 'severe':
                recommendations.append("⚠️ Severe damages detected - immediate professional inspection required")
                recommendations.append("Vehicle may be unsafe to drive - seek immediate repair")
        
        return recommendations
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the Roboflow damage detection model.
        
        Returns:
            Model information dictionary
        """
        return {
            'model_id': self.model_id,
            'api_url': self.api_url,
            'available': self.available,
            'type': 'roboflow_instance_segmentation',
            'description': 'Roboflow car damage detection model',
            'version': '1.0',
            'capabilities': ['damage_detection', 'instance_segmentation', 'confidence_scoring']
        }


# Factory function for easy integration
def create_roboflow_detector(api_key: Optional[str] = None) -> RoboflowDamageDetector:
    """
    Factory function to create a Roboflow damage detector instance.
    
    Args:
        api_key: Optional API key (uses default if not provided)
        
    Returns:
        RoboflowDamageDetector instance
    """
    if api_key is None:
        api_key = "Avx3kjOXZvqSL8o0vqf0"  # Default API key from user input
    
    return RoboflowDamageDetector(api_key=api_key)


if __name__ == "__main__":
    # Test the damage detector
    detector = create_roboflow_detector()
    print(f"Roboflow Damage Detector Available: {detector.is_available()}")
    print(f"Model Info: {detector.get_model_info()}")