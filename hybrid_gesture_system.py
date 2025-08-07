"""
Hybrid Gesture System for BJJ AI Scorekeeping
Combines MediaPipe-based finger counting for scoring with ML-based control gesture classification
"""

import cv2
import numpy as np
import time
import threading
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from enum import Enum

# Import project modules
from gesture_confirmation import DualGestureCoordinator, initialize_dual_gesture_coordinator
from control_gesture_classifier import ControlGestureClassifier, ControlGesture, initialize_control_gesture_classifier
from error_handling_system import ErrorHandlingSystem, ErrorSeverity, ErrorCategory, handle_error, record_success
from pose_utils import FingerCounter, analyze_frame
import scoring

class GestureType(Enum):
    """Types of gestures handled by the hybrid system"""
    SCORING = "scoring"          # Finger counting gestures (2, 3, 4 points, advantage)
    CONTROL = "control"          # Referee control gestures (stop, start, winner, etc.)
    NO_GESTURE = "no_gesture"    # No gesture detected

@dataclass
class HybridGestureResult:
    """Result from hybrid gesture processing"""
    gesture_type: GestureType
    confirmed: bool
    confidence: float
    message: str
    details: Dict[str, Any]
    processing_time: float
    timestamp: datetime
    
    # Scoring gesture specific
    finger_count: Optional[int] = None
    referee_arm: Optional[str] = None
    points: Optional[Union[int, str]] = None
    fighter: Optional[str] = None
    
    # Control gesture specific  
    control_gesture: Optional[ControlGesture] = None
    immediate_action: bool = False
    requires_manual_confirmation: bool = False

@dataclass
class ScoringGesture:
    """Scoring gesture information"""
    finger_count: int
    referee_arm: str
    confidence: float
    points: Union[int, str]
    fighter: str
    timestamp: datetime

class HybridGestureSystem:
    """
    Hybrid gesture recognition system combining:
    1. MediaPipe-based finger counting for scoring (2, 3, 4 points, advantage)
    2. ML-based control gesture classification (stop, start, winner, etc.)
    """
    
    def __init__(self, model_dir: str = "models/control_gestures"):
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        try:
            # MediaPipe finger counter for scoring gestures
            self.finger_counter = FingerCounter()
            self.mediapipe_available = True
            self.logger.info("MediaPipe finger counter initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize MediaPipe finger counter: {e}")
            self.finger_counter = None
            self.mediapipe_available = False
            handle_error("hybrid_gesture_system", e, ErrorSeverity.HIGH, ErrorCategory.SOFTWARE)
        
        try:
            # ML classifier for control gestures
            self.control_classifier = ControlGestureClassifier(model_dir)
            self.control_classifier_available = self.control_classifier.model is not None
            if self.control_classifier_available:
                self.logger.info("Control gesture classifier initialized successfully")
            else:
                self.logger.warning("Control gesture classifier model not available")
        except Exception as e:
            self.logger.error(f"Failed to initialize control gesture classifier: {e}")
            self.control_classifier = None
            self.control_classifier_available = False
            handle_error("hybrid_gesture_system", e, ErrorSeverity.MEDIUM, ErrorCategory.SOFTWARE)
        
        try:
            # Gesture confirmation system
            self.gesture_coordinator = DualGestureCoordinator()
            self.logger.info("Gesture confirmation coordinator initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize gesture coordinator: {e}")
            self.gesture_coordinator = None
            handle_error("hybrid_gesture_system", e, ErrorSeverity.HIGH, ErrorCategory.SOFTWARE)
        
        # Performance tracking
        self.total_frames_processed = 0
        self.successful_detections = 0
        self.scoring_detections = 0
        self.control_detections = 0
        self.processing_times = []
        self.last_scoring_gesture = None
        self.last_control_gesture = None
        
        # Thread safety
        self.lock = threading.Lock()
        
        # System status
        self.system_status = "operational" if self.mediapipe_available else "degraded"
        self.startup_time = datetime.now()
        
        self.logger.info(f"Hybrid gesture system initialized - Status: {self.system_status}")
    
    def process_frame(self, frame: np.ndarray) -> HybridGestureResult:
        """
        Process a frame for both scoring and control gestures
        
        Args:
            frame: Input video frame
            
        Returns:
            HybridGestureResult: Combined gesture processing result
        """
        start_time = time.time()
        timestamp = datetime.now()
        
        with self.lock:
            self.total_frames_processed += 1
        
        if frame is None or frame.size == 0:
            return HybridGestureResult(
                gesture_type=GestureType.NO_GESTURE,
                confirmed=False,
                confidence=0.0,
                message="Invalid frame",
                details={'error': 'Frame is None or empty'},
                processing_time=0.0,
                timestamp=timestamp
            )
        
        try:
            # Process scoring gestures (finger counting)
            scoring_data = self._process_scoring_gestures(frame, timestamp)
            
            # Process control gestures (ML classification)
            control_data = self._process_control_gestures(frame, timestamp)
            
            # Coordinate between both systems using confirmation
            result = self._coordinate_gestures(scoring_data, control_data, frame, timestamp)
            
            # Update performance metrics
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            if len(self.processing_times) > 100:
                self.processing_times.pop(0)
            
            result.processing_time = processing_time
            
            # Record success for error handling
            record_success("hybrid_gesture_system")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing frame: {e}")
            handle_error("hybrid_gesture_system", e, ErrorSeverity.MEDIUM, ErrorCategory.SOFTWARE)
            
            return HybridGestureResult(
                gesture_type=GestureType.NO_GESTURE,
                confirmed=False,
                confidence=0.0,
                message=f"Processing error: {str(e)}",
                details={'error': str(e)},
                processing_time=time.time() - start_time,
                timestamp=timestamp
            )
    
    def _process_scoring_gestures(self, frame: np.ndarray, timestamp: datetime) -> Optional[Dict[str, Any]]:
        """Process scoring gestures using MediaPipe finger counting"""
        if not self.mediapipe_available or self.finger_counter is None:
            return None
        
        try:
            # Analyze frame for finger counting and referee arm
            analysis_result = self.finger_counter.analyze_frame(frame)
            
            finger_counts = analysis_result.get('finger_counts', [])
            referee_arm = analysis_result.get('referee_arm')
            arm_confidence = analysis_result.get('arm_confidence', 0.0)
            
            # Check if we have valid scoring gesture
            if finger_counts and referee_arm and arm_confidence > 0.3:
                # Use the first detected hand (typically the most confident)
                finger_count = finger_counts[0]
                
                # Only process valid scoring finger counts
                if finger_count in [1, 2, 3, 4]:
                    return {
                        'finger_count': finger_count,
                        'referee_arm': referee_arm,
                        'confidence': min(0.9, arm_confidence + 0.1),  # Boost confidence slightly
                        'analysis_result': analysis_result
                    }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error processing scoring gestures: {e}")
            handle_error("scoring_gestures", e, ErrorSeverity.MEDIUM, ErrorCategory.SOFTWARE)
            return None
    
    def _process_control_gestures(self, frame: np.ndarray, timestamp: datetime) -> Optional[Dict[str, Any]]:
        """Process control gestures using ML classifier"""
        if not self.control_classifier_available or self.control_classifier is None:
            return None
        
        try:
            # Use ML classifier to detect control gestures
            prediction_result = self.control_classifier.predict(frame)
            
            gesture = prediction_result.get('gesture')
            confidence = prediction_result.get('confidence', 0.0)
            
            # Only return if we have a valid control gesture with sufficient confidence
            if (gesture != ControlGesture.NO_GESTURE and 
                confidence > 0.7 and 
                'error' not in prediction_result):
                
                return {
                    'gesture': gesture.value,
                    'confidence': confidence,
                    'quality_metrics': prediction_result.get('feature_quality', 0.0),
                    'prediction_result': prediction_result
                }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error processing control gestures: {e}")
            handle_error("control_gestures", e, ErrorSeverity.MEDIUM, ErrorCategory.SOFTWARE)
            return None
    
    def _coordinate_gestures(self, scoring_data: Optional[Dict], control_data: Optional[Dict], 
                           frame: np.ndarray, timestamp: datetime) -> HybridGestureResult:
        """Coordinate between scoring and control gesture detection"""
        
        if self.gesture_coordinator is None:
            # Fallback coordination without confirmation system
            return self._simple_coordination(scoring_data, control_data, timestamp)
        
        try:
            # Use dual gesture coordinator for confirmation
            coordination_result = self.gesture_coordinator.process_dual_detection(
                scoring_data=scoring_data,
                control_data=control_data
            )
            
            final_decision = coordination_result.get('final_decision')
            
            if final_decision and final_decision['type'] != 'none':
                decision_type = final_decision['type']
                result_data = final_decision['result']
                
                if result_data.get('confirmed', False):
                    if decision_type == 'scoring':
                        return self._create_scoring_result(result_data, timestamp)
                    elif decision_type == 'control':
                        return self._create_control_result(result_data, timestamp)
                else:
                    # Gesture detected but not confirmed yet
                    progress = result_data.get('progress', 0.0)
                    message = result_data.get('message', 'Processing...')
                    
                    gesture_type = GestureType.SCORING if decision_type == 'scoring' else GestureType.CONTROL
                    
                    return HybridGestureResult(
                        gesture_type=gesture_type,
                        confirmed=False,
                        confidence=progress,
                        message=f"Confirming {decision_type} gesture: {message}",
                        details={
                            'confirmation_progress': progress,
                            'decision_type': decision_type,
                            'coordination_result': coordination_result
                        },
                        processing_time=0.0,
                        timestamp=timestamp
                    )
            
            # No gesture confirmed
            return HybridGestureResult(
                gesture_type=GestureType.NO_GESTURE,
                confirmed=False,
                confidence=0.0,
                message="No gesture detected or confirmed",
                details={'coordination_result': coordination_result},
                processing_time=0.0,
                timestamp=timestamp
            )
            
        except Exception as e:
            self.logger.error(f"Error in gesture coordination: {e}")
            handle_error("gesture_coordination", e, ErrorSeverity.MEDIUM, ErrorCategory.SOFTWARE)
            return self._simple_coordination(scoring_data, control_data, timestamp)
    
    def _simple_coordination(self, scoring_data: Optional[Dict], control_data: Optional[Dict],
                           timestamp: datetime) -> HybridGestureResult:
        """Simple fallback coordination without confirmation system"""
        
        # Prioritize scoring gestures for critical path
        if scoring_data:
            finger_count = scoring_data['finger_count']
            referee_arm = scoring_data['referee_arm']
            confidence = scoring_data['confidence']
            
            # Determine points and fighter
            points_map = {1: 'advantage', 2: 2, 3: 3, 4: 4}
            points = points_map.get(finger_count, 0)
            fighter = 'dual_belt_fighter' if referee_arm == 'left' else 'single_belt_fighter'
            
            with self.lock:
                self.successful_detections += 1
                self.scoring_detections += 1
                self.last_scoring_gesture = ScoringGesture(
                    finger_count=finger_count,
                    referee_arm=referee_arm,
                    confidence=confidence,
                    points=points,
                    fighter=fighter,
                    timestamp=timestamp
                )
            
            return HybridGestureResult(
                gesture_type=GestureType.SCORING,
                confirmed=True,
                confidence=confidence,
                message=f"Scoring gesture confirmed: {finger_count} fingers ({points} points) for {fighter}",
                details=scoring_data,
                processing_time=0.0,
                timestamp=timestamp,
                finger_count=finger_count,
                referee_arm=referee_arm,
                points=points,
                fighter=fighter
            )
        
        elif control_data:
            gesture_name = control_data['gesture']
            confidence = control_data['confidence']
            control_gesture = ControlGesture(gesture_name)
            
            with self.lock:
                self.successful_detections += 1
                self.control_detections += 1
                self.last_control_gesture = {
                    'gesture': control_gesture,
                    'confidence': confidence,
                    'timestamp': timestamp
                }
            
            # Determine action requirements
            immediate_actions = ['stop_pause', 'start_resume']
            manual_confirmation_required = ['disqualification', 'winner']
            
            return HybridGestureResult(
                gesture_type=GestureType.CONTROL,
                confirmed=True,
                confidence=confidence,
                message=f"Control gesture confirmed: {gesture_name}",
                details=control_data,
                processing_time=0.0,
                timestamp=timestamp,
                control_gesture=control_gesture,
                immediate_action=gesture_name in immediate_actions,
                requires_manual_confirmation=gesture_name in manual_confirmation_required
            )
        
        else:
            return HybridGestureResult(
                gesture_type=GestureType.NO_GESTURE,
                confirmed=False,
                confidence=0.0,
                message="No gesture detected",
                details={},
                processing_time=0.0,
                timestamp=timestamp
            )
    
    def _create_scoring_result(self, result_data: Dict, timestamp: datetime) -> HybridGestureResult:
        """Create scoring gesture result from confirmation data"""
        scoring_info = result_data.get('scoring_info', {})
        finger_count = scoring_info.get('finger_count')
        referee_arm = scoring_info.get('referee_arm')
        points = scoring_info.get('points')
        fighter = scoring_info.get('fighter')
        confidence = result_data.get('quality', 0.0)
        
        with self.lock:
            self.successful_detections += 1
            self.scoring_detections += 1
            self.last_scoring_gesture = ScoringGesture(
                finger_count=finger_count,
                referee_arm=referee_arm,
                confidence=confidence,
                points=points,
                fighter=fighter,
                timestamp=timestamp
            )
        
        return HybridGestureResult(
            gesture_type=GestureType.SCORING,
            confirmed=True,
            confidence=confidence,
            message=result_data.get('message', f"Scoring: {points} for {fighter}"),
            details=result_data,
            processing_time=0.0,
            timestamp=timestamp,
            finger_count=finger_count,
            referee_arm=referee_arm,
            points=points,
            fighter=fighter
        )
    
    def _create_control_result(self, result_data: Dict, timestamp: datetime) -> HybridGestureResult:
        """Create control gesture result from confirmation data"""
        gesture_name = result_data.get('gesture')
        control_info = result_data.get('control_info', {})
        confidence = result_data.get('quality', 0.0)
        
        control_gesture = ControlGesture(gesture_name) if gesture_name else ControlGesture.NO_GESTURE
        
        with self.lock:
            self.successful_detections += 1
            self.control_detections += 1
            self.last_control_gesture = {
                'gesture': control_gesture,
                'confidence': confidence,
                'timestamp': timestamp
            }
        
        return HybridGestureResult(
            gesture_type=GestureType.CONTROL,
            confirmed=True,
            confidence=confidence,
            message=result_data.get('message', f"Control: {gesture_name}"),
            details=result_data,
            processing_time=0.0,
            timestamp=timestamp,
            control_gesture=control_gesture,
            immediate_action=control_info.get('immediate_action', False),
            requires_manual_confirmation=control_info.get('requires_manual_confirmation', False)
        )
    
    def execute_scoring_action(self, result: HybridGestureResult) -> bool:
        """Execute scoring action based on confirmed gesture"""
        if result.gesture_type != GestureType.SCORING or not result.confirmed:
            return False
        
        try:
            # Award points using the scoring system
            scoring.award_points_by_fingers(result.finger_count, result.referee_arm)
            self.logger.info(f"Awarded {result.points} points to {result.fighter}")
            record_success("scoring_execution")
            return True
            
        except Exception as e:
            self.logger.error(f"Error executing scoring action: {e}")
            handle_error("scoring_execution", e, ErrorSeverity.HIGH, ErrorCategory.SOFTWARE)
            return False
    
    def execute_control_action(self, result: HybridGestureResult) -> Dict[str, Any]:
        """Execute control action based on confirmed gesture"""
        if result.gesture_type != GestureType.CONTROL or not result.confirmed:
            return {'success': False, 'message': 'Not a confirmed control gesture'}
        
        try:
            control_gesture = result.control_gesture
            action_result = {'success': False, 'action': control_gesture.value, 'message': ''}
            
            if control_gesture == ControlGesture.START_RESUME:
                scoring.start_match()
                action_result.update({'success': True, 'message': 'Match started/resumed'})
                
            elif control_gesture == ControlGesture.STOP_PAUSE:
                scoring.pause_match()
                action_result.update({'success': True, 'message': 'Match paused'})
                
            elif control_gesture == ControlGesture.WINNER_DECLARATION:
                winner = scoring.end_match()
                action_result.update({'success': True, 'message': f'Match ended, winner: {winner}', 'winner': winner})
                
            elif control_gesture == ControlGesture.ADVANTAGE:
                # This would need additional logic to determine which fighter gets advantage
                action_result.update({'success': False, 'message': 'Advantage gesture needs fighter determination'})
                
            else:
                action_result.update({'success': False, 'message': f'No action defined for {control_gesture.value}'})
            
            if action_result['success']:
                self.logger.info(f"Executed control action: {action_result['message']}")
                record_success("control_execution")
            
            return action_result
            
        except Exception as e:
            self.logger.error(f"Error executing control action: {e}")
            handle_error("control_execution", e, ErrorSeverity.HIGH, ErrorCategory.SOFTWARE)
            return {'success': False, 'message': f'Execution error: {str(e)}'}
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        with self.lock:
            uptime = (datetime.now() - self.startup_time).total_seconds()
            avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0.0
            
            success_rate = (self.successful_detections / max(self.total_frames_processed, 1)) * 100
            
            return {
                'system_status': self.system_status,
                'uptime_seconds': uptime,
                'components': {
                    'mediapipe_available': self.mediapipe_available,
                    'control_classifier_available': self.control_classifier_available,
                    'gesture_coordinator_available': self.gesture_coordinator is not None
                },
                'performance': {
                    'total_frames_processed': self.total_frames_processed,
                    'successful_detections': self.successful_detections,
                    'scoring_detections': self.scoring_detections,
                    'control_detections': self.control_detections,
                    'success_rate_percent': success_rate,
                    'avg_processing_time_ms': avg_processing_time * 1000,
                    'estimated_fps': 1.0 / avg_processing_time if avg_processing_time > 0 else 0
                },
                'last_gestures': {
                    'scoring': {
                        'finger_count': self.last_scoring_gesture.finger_count if self.last_scoring_gesture else None,
                        'referee_arm': self.last_scoring_gesture.referee_arm if self.last_scoring_gesture else None,
                        'points': self.last_scoring_gesture.points if self.last_scoring_gesture else None,
                        'fighter': self.last_scoring_gesture.fighter if self.last_scoring_gesture else None,
                        'timestamp': self.last_scoring_gesture.timestamp.isoformat() if self.last_scoring_gesture else None
                    },
                    'control': {
                        'gesture': self.last_control_gesture['gesture'].value if self.last_control_gesture else None,
                        'confidence': self.last_control_gesture['confidence'] if self.last_control_gesture else None,
                        'timestamp': self.last_control_gesture['timestamp'].isoformat() if self.last_control_gesture else None
                    }
                }
            }
    
    def reset_system(self):
        """Reset system statistics and state"""
        with self.lock:
            self.total_frames_processed = 0
            self.successful_detections = 0
            self.scoring_detections = 0
            self.control_detections = 0
            self.processing_times.clear()
            self.last_scoring_gesture = None
            self.last_control_gesture = None
        
        # Reset gesture coordinator
        if self.gesture_coordinator:
            self.gesture_coordinator.reset_all_systems()
        
        self.logger.info("Hybrid gesture system reset completed")
    
    def shutdown(self):
        """Shutdown the hybrid gesture system"""
        self.logger.info("Shutting down hybrid gesture system")
        
        try:
            # Clean up MediaPipe resources
            if self.finger_counter and hasattr(self.finger_counter, 'hands'):
                self.finger_counter.hands.close()
            if self.finger_counter and hasattr(self.finger_counter, 'pose'):
                self.finger_counter.pose.close()
        except Exception as e:
            self.logger.error(f"Error during MediaPipe cleanup: {e}")
        
        try:
            # Clean up ML classifier resources  
            if self.control_classifier:
                # Any cleanup needed for the classifier
                pass
        except Exception as e:
            self.logger.error(f"Error during classifier cleanup: {e}")
        
        self.logger.info("Hybrid gesture system shutdown completed")


# Global instance
_hybrid_gesture_system = None

def initialize_hybrid_gesture_system(model_dir: str = "models/control_gestures") -> HybridGestureSystem:
    """
    Initialize the global hybrid gesture system
    
    Args:
        model_dir: Directory containing control gesture models
        
    Returns:
        HybridGestureSystem: Initialized system instance
    """
    global _hybrid_gesture_system
    
    try:
        _hybrid_gesture_system = HybridGestureSystem(model_dir)
        logging.info("Hybrid gesture system initialized successfully")
        return _hybrid_gesture_system
    except Exception as e:
        logging.error(f"Failed to initialize hybrid gesture system: {e}")
        handle_error("hybrid_gesture_system_init", e, ErrorSeverity.CRITICAL, ErrorCategory.SOFTWARE)
        raise

def get_hybrid_gesture_system() -> Optional[HybridGestureSystem]:
    """
    Get the global hybrid gesture system instance
    
    Returns:
        HybridGestureSystem or None if not initialized
    """
    return _hybrid_gesture_system

def shutdown_hybrid_gesture_system():
    """Shutdown the global hybrid gesture system"""
    global _hybrid_gesture_system
    
    if _hybrid_gesture_system:
        _hybrid_gesture_system.shutdown()
        _hybrid_gesture_system = None
        logging.info("Global hybrid gesture system shutdown completed")