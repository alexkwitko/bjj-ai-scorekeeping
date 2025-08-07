"""
Comprehensive Error Handling System
Implements proper error handling and recovery
"""

import logging
import traceback
import functools
from typing import Callable, Any, Dict, Optional
from datetime import datetime
import os
import json

class ErrorHandler:
    """
    Centralized error handling system
    """
    
    def __init__(self, log_file: str = "bjj_errors.log"):
        self.log_file = log_file
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        
        # Error statistics
        self.error_count = 0
        self.errors_by_type = {}
        self.last_error_time = None
        
    def handle_error(self, error: Exception, context: str = "", 
                    severity: str = "ERROR") -> Dict:
        """
        Handle an error with proper logging and recovery
        
        Args:
            error: The exception that occurred
            context: Context where error occurred
            severity: ERROR, WARNING, CRITICAL
            
        Returns:
            Error details dictionary
        """
        
        self.error_count += 1
        self.last_error_time = datetime.now()
        
        error_type = type(error).__name__
        if error_type not in self.errors_by_type:
            self.errors_by_type[error_type] = 0
        self.errors_by_type[error_type] += 1
        
        error_details = {
            'timestamp': self.last_error_time.isoformat(),
            'type': error_type,
            'message': str(error),
            'context': context,
            'severity': severity,
            'traceback': traceback.format_exc(),
            'count': self.errors_by_type[error_type]
        }
        
        # Log error
        log_message = f"[{context}] {severity} {error_type}: {str(error)}"
        
        if severity == "CRITICAL":
            self.logger.critical(log_message)
        elif severity == "ERROR":
            self.logger.error(log_message)
        else:
            self.logger.warning(log_message)
        
        # Save detailed error info
        self._save_error_details(error_details)
        
        return error_details
    
    def _save_error_details(self, error_details: Dict):
        """Save detailed error information to JSON file"""
        
        error_file = "error_details.json"
        
        try:
            # Load existing errors
            if os.path.exists(error_file):
                with open(error_file, 'r') as f:
                    errors = json.load(f)
            else:
                errors = []
            
            # Add new error
            errors.append(error_details)
            
            # Keep only last 1000 errors
            if len(errors) > 1000:
                errors = errors[-1000:]
            
            # Save back
            with open(error_file, 'w') as f:
                json.dump(errors, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Failed to save error details: {e}")
    
    def get_error_stats(self) -> Dict:
        """Get error statistics"""
        
        return {
            'total_errors': self.error_count,
            'errors_by_type': self.errors_by_type,
            'last_error_time': self.last_error_time.isoformat() if self.last_error_time else None,
            'most_common_error': max(self.errors_by_type.items(), key=lambda x: x[1])[0] if self.errors_by_type else None
        }

# Global error handler
error_handler = ErrorHandler()

def handle_errors(context: str = "", return_on_error: Any = None):
    """
    Decorator for automatic error handling
    
    Args:
        context: Description of where this function is used
        return_on_error: Value to return if error occurs
    """
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                error_context = context or f"{func.__module__}.{func.__name__}"
                error_handler.handle_error(e, error_context)
                
                # Return safe default
                if return_on_error is not None:
                    return return_on_error
                
                # Return safe defaults based on expected return type
                return_type = func.__annotations__.get('return', None)
                
                if return_type == dict or return_type == Dict:
                    return {'error': str(e), 'success': False}
                elif return_type == list:
                    return []
                elif return_type == bool:
                    return False
                elif return_type == int:
                    return 0
                elif return_type == float:
                    return 0.0
                else:
                    return None
        
        return wrapper
    return decorator

@handle_errors("gesture_detection")
def safe_gesture_detection(frame) -> Dict:
    """Example of protected gesture detection"""
    
    from pose_utils import count_fingers
    
    if frame is None:
        raise ValueError("Frame is None")
    
    result = count_fingers(frame)
    
    if not isinstance(result, dict):
        raise TypeError(f"Expected dict, got {type(result)}")
    
    return result

@handle_errors("database_operation") 
def safe_database_operation(operation: str, data: Dict = None) -> Dict:
    """Example of protected database operation"""
    
    from database_sqlite import db
    
    if operation == "test":
        success = db.test_connection()
        if not success:
            raise ConnectionError("Database connection failed")
        return {'success': True, 'message': 'Database connected'}
    
    return {'success': False, 'error': 'Unknown operation'}

class GracefulDegradation:
    """
    Implements graceful degradation when components fail
    """
    
    def __init__(self):
        self.component_status = {
            'mediapipe': True,
            'database': True,
            'gesture_detection': True,
            'video_stream': True
        }
        
        self.fallback_modes = {
            'mediapipe': 'manual_input',
            'database': 'json_files', 
            'gesture_detection': 'button_controls',
            'video_stream': 'image_upload'
        }
    
    def check_component(self, component: str) -> bool:
        """Check if component is working"""
        
        try:
            if component == 'mediapipe':
                import mediapipe as mp
                return True
            
            elif component == 'database':
                from database_sqlite import db
                return db.test_connection()
            
            elif component == 'gesture_detection':
                from pose_utils import finger_counter
                return finger_counter is not None
            
            elif component == 'video_stream':
                # Test basic video operations
                import cv2
                cap = cv2.VideoCapture(0)
                success = cap.isOpened()
                cap.release()
                return success
            
            return True
            
        except Exception as e:
            error_handler.handle_error(e, f"component_check_{component}")
            return False
    
    def update_component_status(self):
        """Update status of all components"""
        
        for component in self.component_status.keys():
            self.component_status[component] = self.check_component(component)
    
    def get_system_status(self) -> Dict:
        """Get overall system status"""
        
        self.update_component_status()
        
        healthy_components = sum(1 for status in self.component_status.values() if status)
        total_components = len(self.component_status)
        
        system_health = (healthy_components / total_components) * 100
        
        return {
            'system_health_percent': system_health,
            'components': self.component_status,
            'fallback_modes': {
                component: mode 
                for component, mode in self.fallback_modes.items() 
                if not self.component_status.get(component, True)
            },
            'status': 'healthy' if system_health >= 80 else 'degraded' if system_health >= 50 else 'critical'
        }
    
    def get_fallback_for_component(self, component: str) -> Optional[str]:
        """Get fallback mode for failed component"""
        
        if not self.component_status.get(component, True):
            return self.fallback_modes.get(component)
        
        return None

# Global graceful degradation system
graceful_system = GracefulDegradation()

# Recovery functions
class AutoRecovery:
    """
    Automatic service recovery system
    """
    
    def __init__(self):
        self.recovery_attempts = {}
        self.max_attempts = 3
        self.recovery_functions = {
            'mediapipe': self._recover_mediapipe,
            'database': self._recover_database,
            'gesture_detection': self._recover_gesture_detection
        }
    
    def attempt_recovery(self, component: str) -> bool:
        """
        Attempt to recover a failed component
        
        Returns:
            True if recovery successful, False otherwise
        """
        
        if component not in self.recovery_functions:
            return False
        
        # Track attempts
        if component not in self.recovery_attempts:
            self.recovery_attempts[component] = 0
        
        if self.recovery_attempts[component] >= self.max_attempts:
            error_handler.logger.warning(f"Max recovery attempts reached for {component}")
            return False
        
        self.recovery_attempts[component] += 1
        
        try:
            success = self.recovery_functions[component]()
            
            if success:
                self.recovery_attempts[component] = 0  # Reset on success
                error_handler.logger.info(f"Successfully recovered {component}")
            
            return success
            
        except Exception as e:
            error_handler.handle_error(e, f"recovery_{component}")
            return False
    
    def _recover_mediapipe(self) -> bool:
        """Attempt to recover MediaPipe"""
        
        try:
            import mediapipe as mp
            
            # Test MediaPipe initialization
            hands = mp.solutions.hands.Hands()
            hands.close()
            
            return True
            
        except Exception:
            return False
    
    def _recover_database(self) -> bool:
        """Attempt to recover database connection"""
        
        try:
            from database_sqlite import db
            return db.test_connection()
            
        except Exception:
            return False
    
    def _recover_gesture_detection(self) -> bool:
        """Attempt to recover gesture detection"""
        
        try:
            from pose_utils import finger_counter
            
            # Try to reinitialize
            if finger_counter is None:
                import pose_utils
                pose_utils.finger_counter = pose_utils.FingerCounter()
            
            return finger_counter is not None
            
        except Exception:
            return False

# Global auto recovery system
auto_recovery = AutoRecovery()