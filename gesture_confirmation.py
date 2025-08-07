import time
import threading
from collections import deque
from datetime import datetime, timedelta
import numpy as np
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum

class ConfirmationMode(Enum):
    """Confirmation modes for different gesture types"""
    STANDARD = "standard"      # Normal gestures
    STRICT = "strict"          # Critical gestures (submissions)
    RELAXED = "relaxed"        # Simple gestures
    ADAPTIVE = "adaptive"      # Adapts based on conditions

@dataclass
class GestureQualityMetrics:
    """Metrics for gesture quality assessment"""
    confidence: float
    stability: float  # How stable the gesture is over time
    clarity: float    # How clear the gesture is
    lighting_quality: float
    hand_visibility: float

class GestureConfirmationSystem:
    """
    Production-grade gesture confirmation system that prevents false positives
    by requiring consistent gesture detection over time.
    """
    
    def __init__(self, confirmation_time=2.0, confidence_threshold=0.85, 
                 consistency_threshold=0.8, mode=ConfirmationMode.STANDARD):
        """
        Initialize gesture confirmation system.
        
        Args:
            confirmation_time: Seconds gesture must be held (default 2.0)
            confidence_threshold: Minimum confidence for valid detection (default 0.85)
            consistency_threshold: Percentage of frames that must detect same gesture (default 0.8)
            mode: Confirmation mode (standard, strict, relaxed, adaptive)
        """
        self.confirmation_time = confirmation_time
        self.confidence_threshold = confidence_threshold
        self.consistency_threshold = consistency_threshold
        self.mode = mode
        
        # Adaptive thresholds based on mode
        self._setup_mode_parameters()
        
        self.logger = logging.getLogger(__name__)
        
    def _setup_mode_parameters(self):
        """Setup parameters based on confirmation mode"""
        if self.mode == ConfirmationMode.STRICT:
            self.confirmation_time *= 1.5  # Longer hold time
            self.confidence_threshold = max(self.confidence_threshold, 0.90)
            self.consistency_threshold = max(self.consistency_threshold, 0.85)
        elif self.mode == ConfirmationMode.RELAXED:
            self.confirmation_time *= 0.7  # Shorter hold time
            self.confidence_threshold = min(self.confidence_threshold, 0.75)
            self.consistency_threshold = min(self.consistency_threshold, 0.70)
        elif self.mode == ConfirmationMode.ADAPTIVE:
            # Will adapt dynamically based on conditions
            pass
        
        # Tracking dictionaries
        self.gesture_buffers = {}  # Store recent detections per gesture
        self.gesture_start_times = {}  # Track when gesture first detected
        self.confirmed_gestures = {}  # Track recently confirmed gestures to prevent duplicates
        self.active_gesture = None  # Currently confirming gesture
        self.confirmation_progress = 0.0  # Progress percentage (0-1)
        
        # Enhanced tracking
        self.gesture_quality_history = {}  # Track quality metrics
        self.environmental_factors = {}  # Lighting, noise, etc.
        self.confirmation_attempts = {}  # Track failed attempts
        self.gesture_context = {}  # Context information
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Cooldown to prevent duplicate scoring
        self.cooldown_period = 3.0  # Seconds before same gesture can be scored again
        
        # Performance tracking
        self.false_positive_count = 0
        self.confirmed_count = 0
        self.processing_errors = 0
        
    def process_detection(self, gesture_name, confidence, timestamp=None, 
                         quality_metrics=None, context=None):
        """
        Process a new gesture detection with enhanced quality assessment.
        
        Args:
            gesture_name: Name of detected gesture
            confidence: Confidence score (0-1)
            timestamp: Optional timestamp (uses current time if None)
            quality_metrics: Optional quality assessment
            context: Optional context information
            
        Returns:
            dict: {
                'confirmed': bool,  # Whether gesture is confirmed
                'gesture': str,  # Name of confirmed gesture
                'progress': float,  # Confirmation progress (0-1)
                'message': str,  # Status message
                'quality': float,  # Overall quality score
                'requirements_met': dict  # Which requirements are satisfied
            }
        """
        with self.lock:
            if timestamp is None:
                timestamp = datetime.now()
            
            # Check if gesture is in cooldown
            if self._is_in_cooldown(gesture_name, timestamp):
                return {
                    'confirmed': False,
                    'gesture': gesture_name,
                    'progress': 0.0,
                    'message': f'{gesture_name} in cooldown period',
                    'quality': 0.0,
                    'requirements_met': {'cooldown': False}
                }
            
            # Enhanced confidence check with adaptive thresholds
            adapted_threshold = self._get_adaptive_confidence_threshold(gesture_name, quality_metrics)
            
            if confidence < adapted_threshold:
                self._record_failed_attempt(gesture_name, "low_confidence", confidence)
                self._reset_gesture(gesture_name)
                return {
                    'confirmed': False,
                    'gesture': gesture_name,
                    'progress': 0.0,
                    'message': f'Confidence too low: {confidence:.2f} (required: {adapted_threshold:.2f})',
                    'quality': confidence,
                    'requirements_met': {'confidence': False}
                }
            
            # Initialize buffer if needed
            if gesture_name not in self.gesture_buffers:
                self.gesture_buffers[gesture_name] = deque(maxlen=30)  # ~1 second at 30fps
                self.gesture_start_times[gesture_name] = timestamp
            
            # Add detection to buffer with enhanced data
            detection_data = {
                'confidence': confidence,
                'timestamp': timestamp,
                'quality_metrics': quality_metrics,
                'context': context
            }
            
            self.gesture_buffers[gesture_name].append(detection_data)
            
            # Update quality history
            if gesture_name not in self.gesture_quality_history:
                self.gesture_quality_history[gesture_name] = deque(maxlen=50)
            
            overall_quality = self._calculate_overall_quality(quality_metrics, confidence)
            self.gesture_quality_history[gesture_name].append(overall_quality)
            
            # Check if we have enough consistent detections
            result = self._check_confirmation(gesture_name, timestamp)
            
            # Update active gesture for UI feedback
            if result['progress'] > 0:
                self.active_gesture = gesture_name
                self.confirmation_progress = result['progress']
            else:
                self.active_gesture = None
                self.confirmation_progress = 0.0
            
            # Add environmental context
            result['environmental_factors'] = self._assess_environment()
            
            return result
    
    def _check_confirmation(self, gesture_name, current_time):
        """
        Check if gesture has been held long enough with sufficient consistency.
        """
        buffer = self.gesture_buffers[gesture_name]
        start_time = self.gesture_start_times[gesture_name]
        
        # Calculate time elapsed
        time_elapsed = (current_time - start_time).total_seconds()
        
        # Not enough time yet
        if time_elapsed < self.confirmation_time:
            progress = time_elapsed / self.confirmation_time
            return {
                'confirmed': False,
                'gesture': gesture_name,
                'progress': progress,
                'message': f'Hold for {self.confirmation_time - time_elapsed:.1f}s more'
            }
        
        # Check consistency over confirmation period
        recent_detections = [
            d for d in buffer 
            if (current_time - d['timestamp']).total_seconds() <= self.confirmation_time
        ]
        
        if not recent_detections:
            self._reset_gesture(gesture_name)
            return {
                'confirmed': False,
                'gesture': gesture_name,
                'progress': 0.0,
                'message': 'No recent detections',
                'quality': 0.0,
                'requirements_met': {'recent_detections': False}
            }
        
        # Calculate enhanced metrics
        confidences = [d['confidence'] for d in recent_detections]
        avg_confidence = np.mean(confidences)
        confidence_stability = 1.0 - np.std(confidences) / max(np.mean(confidences), 0.1)
        
        # Estimate FPS dynamically based on actual detection rate
        time_span = (recent_detections[-1]['timestamp'] - recent_detections[0]['timestamp']).total_seconds()
        estimated_fps = len(recent_detections) / max(time_span, 0.1)
        expected_detections = self.confirmation_time * min(estimated_fps, 30)  # Cap at 30fps
        consistency = len(recent_detections) / max(expected_detections, 1)
        
        # Calculate quality metrics
        quality_scores = []
        for detection in recent_detections:
            if detection.get('quality_metrics'):
                quality_scores.append(self._calculate_overall_quality(
                    detection['quality_metrics'], detection['confidence']
                ))
            else:
                quality_scores.append(detection['confidence'])
        
        avg_quality = np.mean(quality_scores) if quality_scores else avg_confidence
        
        # Requirements check
        requirements_met = {
            'confidence': avg_confidence >= self.confidence_threshold,
            'consistency': consistency >= self.consistency_threshold,
            'stability': confidence_stability >= 0.7,
            'quality': avg_quality >= 0.6,
            'time_held': time_elapsed >= self.confirmation_time
        }
        
        # Check if gesture meets all criteria
        all_requirements_met = all(requirements_met.values())
        
        if all_requirements_met:
            # Gesture confirmed!
            self._mark_confirmed(gesture_name, current_time)
            self._reset_gesture(gesture_name)
            self.confirmed_count += 1
            
            return {
                'confirmed': True,
                'gesture': gesture_name,
                'progress': 1.0,
                'message': f'{gesture_name} CONFIRMED! (confidence: {avg_confidence:.2f}, quality: {avg_quality:.2f})',
                'quality': avg_quality,
                'requirements_met': requirements_met,
                'final_metrics': {
                    'confidence': avg_confidence,
                    'consistency': consistency,
                    'stability': confidence_stability,
                    'detection_count': len(recent_detections)
                }
            }
        else:
            # Determine what's missing
            missing_requirements = [k for k, v in requirements_met.items() if not v]
            
            return {
                'confirmed': False,
                'gesture': gesture_name,
                'progress': time_elapsed / self.confirmation_time,
                'message': f'Missing requirements: {", ".join(missing_requirements)}',
                'quality': avg_quality,
                'requirements_met': requirements_met,
                'metrics': {
                    'confidence': avg_confidence,
                    'consistency': consistency,
                    'stability': confidence_stability
                }
            }
    
    def _reset_gesture(self, gesture_name):
        """Reset tracking for a gesture."""
        if gesture_name in self.gesture_buffers:
            del self.gesture_buffers[gesture_name]
        if gesture_name in self.gesture_start_times:
            del self.gesture_start_times[gesture_name]
    
    def _mark_confirmed(self, gesture_name, timestamp):
        """Mark gesture as confirmed and start cooldown."""
        self.confirmed_gestures[gesture_name] = timestamp
    
    def _is_in_cooldown(self, gesture_name, current_time):
        """Check if gesture is in cooldown period."""
        if gesture_name not in self.confirmed_gestures:
            return False
        
        last_confirmed = self.confirmed_gestures[gesture_name]
        time_since_confirmed = (current_time - last_confirmed).total_seconds()
        
        if time_since_confirmed < self.cooldown_period:
            return True
        else:
            # Cooldown expired, remove from confirmed list
            del self.confirmed_gestures[gesture_name]
            return False
    
    def reset_all(self):
        """Reset all gesture tracking."""
        with self.lock:
            self.gesture_buffers.clear()
            self.gesture_start_times.clear()
            self.confirmed_gestures.clear()
            self.active_gesture = None
            self.confirmation_progress = 0.0
    
    def get_status(self):
        """Get current confirmation system status."""
        with self.lock:
            return {
                'active_gesture': self.active_gesture,
                'progress': self.confirmation_progress,
                'tracking_gestures': list(self.gesture_buffers.keys()),
                'confirmed_gestures': list(self.confirmed_gestures.keys())
            }


class FingerCountConfirmation(GestureConfirmationSystem):
    """
    Specialized confirmation system for finger counting with referee arm detection.
    """
    
    def __init__(self):
        # Finger counts need higher confidence and longer hold time
        super().__init__(
            confirmation_time=2.0,  # 2 seconds hold
            confidence_threshold=0.90,  # 90% confidence required
            consistency_threshold=0.85  # 85% of frames must detect same count
        )
        
        # Track finger count with arm side
        self.last_confirmed_count = None
        self.last_confirmed_arm = None
        
    def process_finger_count(self, finger_count, referee_arm, confidence, timestamp=None):
        """
        Process finger count detection with referee arm.
        
        Args:
            finger_count: Number of fingers detected (1-5)
            referee_arm: 'left' or 'right' arm detected
            confidence: Detection confidence (0-1)
            timestamp: Optional timestamp
            
        Returns:
            dict: Confirmation result with scoring information
        """
        # Create unique gesture name combining count and arm
        if referee_arm and finger_count in [1, 2, 3, 4]:
            gesture_name = f"{finger_count}_fingers_{referee_arm}_arm"
            
            # Process through parent confirmation system
            result = self.process_detection(gesture_name, confidence, timestamp)
            
            # Add finger count specific information
            if result['confirmed']:
                self.last_confirmed_count = finger_count
                self.last_confirmed_arm = referee_arm
                
                # Determine points based on finger count
                points_map = {1: 'advantage', 2: 2, 3: 3, 4: 4}
                points = points_map.get(finger_count, 0)
                
                # Determine fighter based on arm
                fighter = 'dual_belt_fighter' if referee_arm == 'left' else 'single_belt_fighter'
                
                result['scoring_info'] = {
                    'finger_count': finger_count,
                    'referee_arm': referee_arm,
                    'points': points,
                    'fighter': fighter
                }
            
            return result
        else:
            # Invalid finger count or no arm detected
            return {
                'confirmed': False,
                'gesture': f'{finger_count}_fingers',
                'progress': 0.0,
                'message': 'Invalid finger count or no referee arm detected'
            }

class ControlGestureConfirmation(GestureConfirmationSystem):
    """
    Specialized confirmation system for referee control gestures.
    """
    
    def __init__(self):
        # Control gestures can be confirmed faster with lower thresholds
        super().__init__(
            confirmation_time=1.5,  # 1.5 seconds hold
            confidence_threshold=0.80,  # 80% confidence required  
            consistency_threshold=0.75,  # 75% of frames must detect same gesture
            mode=ConfirmationMode.ADAPTIVE  # Use adaptive mode for control gestures
        )
        
        # Track control gesture history
        self.last_confirmed_control = None
        self.control_gesture_priority = {
            'advantage': 5,
            'stop_pause': 4, 
            'disqualification': 4,
            'winner': 3,
            'start_resume': 2,
            'stalling': 1,
            'boundary': 1,
            'gi_adjustment': 1,
            'belt_adjustment': 1
        }
    
    def process_control_gesture(self, gesture_name: str, confidence: float, 
                               timestamp=None, quality_metrics=None) -> Dict:
        """
        Process control gesture detection with specialized logic
        
        Args:
            gesture_name: Name of control gesture
            confidence: Detection confidence (0-1)
            timestamp: Optional timestamp
            quality_metrics: Optional quality assessment
            
        Returns:
            dict: Confirmation result with control gesture specifics
        """
        # Use parent class processing with enhancements
        result = self.process_detection(
            gesture_name=gesture_name,
            confidence=confidence,
            timestamp=timestamp,
            quality_metrics=quality_metrics
        )
        
        if result['confirmed']:
            self.last_confirmed_control = gesture_name
            
            # Add control gesture specific information
            result['control_info'] = {
                'gesture_type': 'control',
                'priority': self.control_gesture_priority.get(gesture_name, 1),
                'requires_manual_confirmation': gesture_name in ['disqualification', 'winner'],
                'immediate_action': gesture_name in ['stop_pause', 'start_resume']
            }
        
        return result

class DualGestureCoordinator:
    """
    Coordinates between scoring and control gesture confirmation systems
    """
    
    def __init__(self):
        self.scoring_confirmation = FingerCountConfirmation()
        self.control_confirmation = ControlGestureConfirmation()
        
        # Coordination state
        self.active_gesture_type = None  # 'scoring' or 'control'
        self.gesture_conflict_resolver = 'priority_based'  # How to resolve conflicts
        
        self.logger = logging.getLogger(__name__)
    
    def process_dual_detection(self, scoring_data: Optional[Dict] = None,
                              control_data: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Process both scoring and control gesture detections
        
        Args:
            scoring_data: {'finger_count': int, 'referee_arm': str, 'confidence': float}
            control_data: {'gesture': str, 'confidence': float, 'quality_metrics': dict}
        
        Returns:
            dict: Coordinated gesture result
        """
        results = {
            'scoring_result': None,
            'control_result': None,
            'final_decision': None,
            'conflict_resolution': None
        }
        
        # Process scoring gesture if provided
        if scoring_data:
            results['scoring_result'] = self.scoring_confirmation.process_finger_count(
                finger_count=scoring_data['finger_count'],
                referee_arm=scoring_data['referee_arm'],
                confidence=scoring_data['confidence']
            )
        
        # Process control gesture if provided
        if control_data:
            results['control_result'] = self.control_confirmation.process_control_gesture(
                gesture_name=control_data['gesture'],
                confidence=control_data['confidence'],
                quality_metrics=control_data.get('quality_metrics')
            )
        
        # Resolve conflicts if both are detected
        if results['scoring_result'] and results['control_result']:
            results['final_decision'] = self._resolve_gesture_conflict(
                results['scoring_result'], 
                results['control_result']
            )
        elif results['scoring_result']:
            results['final_decision'] = {
                'type': 'scoring',
                'result': results['scoring_result']
            }
        elif results['control_result']:
            results['final_decision'] = {
                'type': 'control', 
                'result': results['control_result']
            }
        else:
            results['final_decision'] = {
                'type': 'none',
                'message': 'No gestures detected or confirmed'
            }
        
        return results
    
    def _resolve_gesture_conflict(self, scoring_result: Dict, control_result: Dict) -> Dict:
        """
        Resolve conflicts when both gesture types are confirmed
        """
        scoring_confirmed = scoring_result.get('confirmed', False)
        control_confirmed = control_result.get('confirmed', False)
        
        # No conflict if only one is confirmed
        if scoring_confirmed and not control_confirmed:
            return {'type': 'scoring', 'result': scoring_result, 'reason': 'Only scoring confirmed'}
        
        if control_confirmed and not scoring_confirmed:
            return {'type': 'control', 'result': control_result, 'reason': 'Only control confirmed'}
        
        # Both confirmed - apply resolution rules
        if scoring_confirmed and control_confirmed:
            scoring_confidence = scoring_result.get('progress', 0.0)
            control_confidence = control_result.get('progress', 0.0)
            
            # Priority rules: scoring takes precedence unless control has much higher confidence
            if control_confidence > scoring_confidence + 0.3:
                return {
                    'type': 'control',
                    'result': control_result,
                    'reason': 'Control gesture much higher confidence',
                    'conflict_resolution': 'control_priority'
                }
            else:
                return {
                    'type': 'scoring',
                    'result': scoring_result,
                    'reason': 'Scoring gesture priority (critical path)',
                    'conflict_resolution': 'scoring_priority'
                }
        
        # Neither confirmed but both detected
        return {
            'type': 'none',
            'message': 'Conflict - neither gesture fully confirmed',
            'conflict_resolution': 'no_decision'
        }
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get status of both confirmation systems
        """
        return {
            'scoring_confirmation': self.scoring_confirmation.get_advanced_status(),
            'control_confirmation': self.control_confirmation.get_advanced_status(),
            'active_gesture_type': self.active_gesture_type,
            'conflict_resolver': self.gesture_conflict_resolver
        }
    
    def reset_all_systems(self):
        """
        Reset both confirmation systems
        """
        self.scoring_confirmation.reset_all()
        self.control_confirmation.reset_all()
        self.active_gesture_type = None
        
        self.logger.info("All gesture confirmation systems reset")


# Global instances
dual_gesture_coordinator = None

def initialize_dual_gesture_coordinator():
    """
    Initialize the dual gesture coordination system
    """
    global dual_gesture_coordinator
    dual_gesture_coordinator = DualGestureCoordinator()
    return dual_gesture_coordinator
    
    def _setup_mode_parameters(self):
        """Setup parameters based on confirmation mode"""
        if self.mode == ConfirmationMode.STRICT:
            self.confirmation_time = max(self.confirmation_time, 3.0)
            self.confidence_threshold = max(self.confidence_threshold, 0.95)
            self.consistency_threshold = max(self.consistency_threshold, 0.9)
        elif self.mode == ConfirmationMode.RELAXED:
            self.confirmation_time = min(self.confirmation_time, 1.5)
            self.confidence_threshold = min(self.confidence_threshold, 0.75)
            self.consistency_threshold = min(self.consistency_threshold, 0.7)
        elif self.mode == ConfirmationMode.ADAPTIVE:
            # Parameters will adapt based on conditions
            self.base_confirmation_time = self.confirmation_time
            self.base_confidence_threshold = self.confidence_threshold
            self.base_consistency_threshold = self.consistency_threshold
    
    def _get_adaptive_confidence_threshold(self, gesture_name: str, 
                                         quality_metrics: Optional[GestureQualityMetrics]) -> float:
        """Get adaptive confidence threshold based on conditions"""
        if self.mode != ConfirmationMode.ADAPTIVE:
            return self.confidence_threshold
        
        threshold = self.base_confidence_threshold
        
        # Adjust based on quality metrics
        if quality_metrics:
            # Lower threshold for high quality gestures
            if quality_metrics.clarity > 0.8 and quality_metrics.stability > 0.8:
                threshold *= 0.9
            # Higher threshold for poor quality
            elif quality_metrics.clarity < 0.5 or quality_metrics.lighting_quality < 0.5:
                threshold *= 1.1
        
        # Adjust based on previous failed attempts
        if gesture_name in self.confirmation_attempts:
            failed_attempts = len(self.confirmation_attempts[gesture_name])
            if failed_attempts > 3:
                # Lower threshold after multiple failures
                threshold *= (0.95 ** min(failed_attempts - 3, 5))
        
        return min(max(threshold, 0.6), 0.98)  # Clamp between 0.6 and 0.98
    
    def _calculate_overall_quality(self, quality_metrics: Optional[GestureQualityMetrics], 
                                 confidence: float) -> float:
        """Calculate overall quality score"""
        if not quality_metrics:
            return confidence
        
        return (
            confidence * 0.3 +
            quality_metrics.confidence * 0.2 +
            quality_metrics.stability * 0.2 +
            quality_metrics.clarity * 0.15 +
            quality_metrics.lighting_quality * 0.1 +
            quality_metrics.hand_visibility * 0.05
        )
    
    def _record_failed_attempt(self, gesture_name: str, reason: str, confidence: float):
        """Record failed confirmation attempt for analysis"""
        if gesture_name not in self.confirmation_attempts:
            self.confirmation_attempts[gesture_name] = []
        
        self.confirmation_attempts[gesture_name].append({
            'timestamp': datetime.now(),
            'reason': reason,
            'confidence': confidence
        })
        
        # Keep only recent attempts
        if len(self.confirmation_attempts[gesture_name]) > 20:
            self.confirmation_attempts[gesture_name] = self.confirmation_attempts[gesture_name][-10:]
    
    def _assess_environment(self) -> Dict[str, Any]:
        """Assess environmental factors affecting gesture recognition"""
        # This would be enhanced with actual sensor data in production
        return {
            'lighting_condition': 'good',  # Would be calculated from frame analysis
            'noise_level': 'low',
            'stability': 'high',
            'camera_quality': 'good'
        }
    
    def get_advanced_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        with self.lock:
            # Calculate success rate
            total_attempts = self.confirmed_count + self.false_positive_count
            success_rate = self.confirmed_count / max(total_attempts, 1)
            
            # Get average quality for active gestures
            avg_quality = {}
            for gesture, quality_history in self.gesture_quality_history.items():
                if quality_history:
                    avg_quality[gesture] = sum(quality_history) / len(quality_history)
            
            return {
                'active_gesture': self.active_gesture,
                'progress': self.confirmation_progress,
                'mode': self.mode.value,
                'tracking_gestures': list(self.gesture_buffers.keys()),
                'confirmed_gestures': list(self.confirmed_gestures.keys()),
                'statistics': {
                    'confirmed_count': self.confirmed_count,
                    'false_positive_count': self.false_positive_count,
                    'success_rate': success_rate,
                    'processing_errors': self.processing_errors
                },
                'quality_metrics': avg_quality,
                'failed_attempts': {k: len(v) for k, v in self.confirmation_attempts.items()},
                'environmental_factors': self.environmental_factors
            }
    
    def set_mode(self, mode: ConfirmationMode):
        """Change confirmation mode"""
        with self.lock:
            self.mode = mode
            self._setup_mode_parameters()
            # Reset current tracking to apply new parameters
            self.gesture_buffers.clear()
            self.gesture_start_times.clear()
    
    def calibrate_thresholds(self, gesture_samples: List[Dict[str, Any]]) -> bool:
        """Calibrate thresholds based on sample gestures"""
        try:
            if len(gesture_samples) < 10:
                self.logger.warning("Need at least 10 samples for calibration")
                return False
            
            # Analyze successful vs failed gestures
            successful_confidences = []
            failed_confidences = []
            
            for sample in gesture_samples:
                if sample.get('confirmed', False):
                    successful_confidences.append(sample['confidence'])
                else:
                    failed_confidences.append(sample['confidence'])
            
            if successful_confidences and failed_confidences:
                # Set threshold between successful and failed
                success_mean = np.mean(successful_confidences)
                fail_mean = np.mean(failed_confidences)
                
                # Use point halfway between means, but not too low
                new_threshold = max((success_mean + fail_mean) / 2, 0.7)
                self.confidence_threshold = new_threshold
                
                self.logger.info(f"Calibrated confidence threshold to {new_threshold:.3f}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Calibration failed: {e}")
            return False
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get detailed performance metrics"""
        with self.lock:
            total_detections = sum(len(buffer) for buffer in self.gesture_buffers.values())
            
            # Calculate average quality
            all_qualities = []
            for quality_history in self.gesture_quality_history.values():
                all_qualities.extend(quality_history)
            
            avg_quality = np.mean(all_qualities) if all_qualities else 0.0
            
            # Failed attempt analysis
            total_failed_attempts = sum(len(attempts) for attempts in self.confirmation_attempts.values())
            
            return {
                'total_detections': total_detections,
                'confirmed_gestures': self.confirmed_count,
                'false_positives': self.false_positive_count,
                'processing_errors': self.processing_errors,
                'failed_attempts': total_failed_attempts,
                'average_quality': avg_quality,
                'current_thresholds': {
                    'confidence': self.confidence_threshold,
                    'consistency': self.consistency_threshold,
                    'confirmation_time': self.confirmation_time
                },
                'mode': self.mode.value,
                'active_gestures_count': len(self.gesture_buffers)
            }