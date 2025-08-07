"""
Error Handling System for BJJ AI Application

This module provides a comprehensive error handling and monitoring system
for tracking errors, successes, and system performance across all components.
"""

import logging
import json
import time
from enum import Enum, auto
from datetime import datetime, timedelta
from collections import defaultdict, deque
from typing import Dict, List, Optional, Any
import threading


class ErrorSeverity(Enum):
    """Severity levels for errors"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ErrorCategory(Enum):
    """Categories of errors that can occur"""
    SOFTWARE = "SOFTWARE"
    HARDWARE = "HARDWARE"
    NETWORK = "NETWORK"
    FILESYSTEM = "FILESYSTEM"
    PERMISSION = "PERMISSION"
    CONFIGURATION = "CONFIGURATION"
    USER_INPUT = "USER_INPUT"
    EXTERNAL_SERVICE = "EXTERNAL_SERVICE"
    MODEL_INFERENCE = "MODEL_INFERENCE"
    VIDEO_PROCESSING = "VIDEO_PROCESSING"
    GESTURE_RECOGNITION = "GESTURE_RECOGNITION"
    DATABASE = "DATABASE"
    UNKNOWN = "UNKNOWN"


class ErrorRecord:
    """Represents a single error occurrence"""
    
    def __init__(self, component: str, error: Exception, severity: ErrorSeverity, 
                 category: ErrorCategory, timestamp: Optional[datetime] = None):
        self.component = component
        self.error = error
        self.error_message = str(error)
        self.error_type = type(error).__name__
        self.severity = severity
        self.category = category
        self.timestamp = timestamp or datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error record to dictionary"""
        return {
            'component': self.component,
            'error_message': self.error_message,
            'error_type': self.error_type,
            'severity': self.severity.value,
            'category': self.category.value,
            'timestamp': self.timestamp.isoformat()
        }


class SuccessRecord:
    """Represents a successful operation"""
    
    def __init__(self, component: str, timestamp: Optional[datetime] = None):
        self.component = component
        self.timestamp = timestamp or datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert success record to dictionary"""
        return {
            'component': self.component,
            'timestamp': self.timestamp.isoformat()
        }


class ErrorHandlingSystem:
    """Main error handling and monitoring system"""
    
    def __init__(self, max_error_history: int = 1000, max_success_history: int = 500):
        self.logger = logging.getLogger(__name__)
        self.max_error_history = max_error_history
        self.max_success_history = max_success_history
        
        # Thread-safe storage
        self._lock = threading.RLock()
        
        # Error tracking
        self.errors: deque = deque(maxlen=max_error_history)
        self.error_counts = defaultdict(int)
        self.component_errors = defaultdict(list)
        self.severity_counts = defaultdict(int)
        self.category_counts = defaultdict(int)
        
        # Success tracking
        self.successes: deque = deque(maxlen=max_success_history)
        self.success_counts = defaultdict(int)
        
        # Performance tracking
        self.component_health = defaultdict(dict)
        self.last_cleanup = time.time()
        
        # Initialize logger
        self._setup_logger()
    
    def _setup_logger(self):
        """Setup dedicated error handler logger"""
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def handle_error(self, component: str, error: Exception, 
                    severity: ErrorSeverity, category: ErrorCategory) -> None:
        """
        Handle and record an error
        
        Args:
            component: Name of the component where error occurred
            error: The exception that occurred
            severity: Severity level of the error
            category: Category/type of the error
        """
        with self._lock:
            try:
                # Create error record
                error_record = ErrorRecord(component, error, severity, category)
                
                # Store error
                self.errors.append(error_record)
                self.error_counts[component] += 1
                self.component_errors[component].append(error_record)
                self.severity_counts[severity.value] += 1
                self.category_counts[category.value] += 1
                
                # Update component health
                self._update_component_health(component, success=False)
                
                # Log based on severity
                log_message = f"[{component}] {severity.value} {category.value} Error: {str(error)}"
                
                if severity == ErrorSeverity.CRITICAL:
                    self.logger.critical(log_message)
                elif severity == ErrorSeverity.HIGH:
                    self.logger.error(log_message)
                elif severity == ErrorSeverity.MEDIUM:
                    self.logger.warning(log_message)
                else:  # LOW
                    self.logger.info(log_message)
                
                # Cleanup old records periodically
                self._periodic_cleanup()
                
            except Exception as e:
                # Avoid recursive error handling
                self.logger.error(f"Error in error handling system: {str(e)}")
    
    def record_success(self, component: str) -> None:
        """
        Record a successful operation
        
        Args:
            component: Name of the component that succeeded
        """
        with self._lock:
            try:
                # Create success record
                success_record = SuccessRecord(component)
                
                # Store success
                self.successes.append(success_record)
                self.success_counts[component] += 1
                
                # Update component health
                self._update_component_health(component, success=True)
                
                # Log success (debug level to avoid noise)
                self.logger.debug(f"[{component}] Operation completed successfully")
                
            except Exception as e:
                self.logger.error(f"Error recording success: {str(e)}")
    
    def _update_component_health(self, component: str, success: bool) -> None:
        """Update health metrics for a component"""
        if component not in self.component_health:
            self.component_health[component] = {
                'total_operations': 0,
                'successful_operations': 0,
                'error_operations': 0,
                'success_rate': 0.0,
                'last_activity': None,
                'recent_errors': deque(maxlen=10)
            }
        
        health = self.component_health[component]
        health['total_operations'] += 1
        health['last_activity'] = datetime.now()
        
        if success:
            health['successful_operations'] += 1
        else:
            health['error_operations'] += 1
            health['recent_errors'].append(datetime.now())
        
        # Calculate success rate
        if health['total_operations'] > 0:
            health['success_rate'] = health['successful_operations'] / health['total_operations']
    
    def get_error_stats(self, component: Optional[str] = None, 
                       time_window_hours: Optional[int] = None) -> Dict[str, Any]:
        """
        Get comprehensive error statistics
        
        Args:
            component: Filter by specific component (optional)
            time_window_hours: Only include errors from last N hours (optional)
            
        Returns:
            Dictionary containing error statistics
        """
        with self._lock:
            now = datetime.now()
            cutoff_time = None
            if time_window_hours:
                cutoff_time = now - timedelta(hours=time_window_hours)
            
            # Filter errors
            filtered_errors = []
            for error in self.errors:
                if cutoff_time and error.timestamp < cutoff_time:
                    continue
                if component and error.component != component:
                    continue
                filtered_errors.append(error)
            
            # Filter successes
            filtered_successes = []
            for success in self.successes:
                if cutoff_time and success.timestamp < cutoff_time:
                    continue
                if component and success.component != component:
                    continue
                filtered_successes.append(success)
            
            # Calculate statistics
            stats = {
                'total_errors': len(filtered_errors),
                'total_successes': len(filtered_successes),
                'error_rate': 0.0,
                'errors_by_component': defaultdict(int),
                'errors_by_severity': defaultdict(int),
                'errors_by_category': defaultdict(int),
                'successes_by_component': defaultdict(int),
                'component_health': {},
                'recent_critical_errors': [],
                'time_window_hours': time_window_hours,
                'generated_at': now.isoformat()
            }
            
            # Process filtered errors
            for error in filtered_errors:
                stats['errors_by_component'][error.component] += 1
                stats['errors_by_severity'][error.severity.value] += 1
                stats['errors_by_category'][error.category.value] += 1
                
                if error.severity == ErrorSeverity.CRITICAL:
                    stats['recent_critical_errors'].append(error.to_dict())
            
            # Process filtered successes
            for success in filtered_successes:
                stats['successes_by_component'][success.component] += 1
            
            # Calculate error rate
            total_operations = stats['total_errors'] + stats['total_successes']
            if total_operations > 0:
                stats['error_rate'] = stats['total_errors'] / total_operations
            
            # Add component health information
            if component:
                if component in self.component_health:
                    stats['component_health'][component] = dict(self.component_health[component])
                    # Convert deque to list for JSON serialization
                    if 'recent_errors' in stats['component_health'][component]:
                        stats['component_health'][component]['recent_errors'] = list(
                            stats['component_health'][component]['recent_errors']
                        )
            else:
                for comp, health in self.component_health.items():
                    stats['component_health'][comp] = dict(health)
                    # Convert deque to list for JSON serialization
                    if 'recent_errors' in stats['component_health'][comp]:
                        stats['component_health'][comp]['recent_errors'] = list(
                            stats['component_health'][comp]['recent_errors']
                        )
            
            # Convert defaultdicts to regular dicts for JSON serialization
            stats['errors_by_component'] = dict(stats['errors_by_component'])
            stats['errors_by_severity'] = dict(stats['errors_by_severity'])
            stats['errors_by_category'] = dict(stats['errors_by_category'])
            stats['successes_by_component'] = dict(stats['successes_by_component'])
            
            return stats
    
    def get_component_health(self, component: str) -> Dict[str, Any]:
        """Get health information for a specific component"""
        with self._lock:
            if component not in self.component_health:
                return {
                    'component': component,
                    'status': 'unknown',
                    'message': 'No activity recorded for this component'
                }
            
            health = self.component_health[component]
            
            # Determine health status
            success_rate = health['success_rate']
            recent_error_count = len(health['recent_errors'])
            
            if success_rate >= 0.95 and recent_error_count == 0:
                status = 'healthy'
            elif success_rate >= 0.90 and recent_error_count <= 2:
                status = 'good'
            elif success_rate >= 0.75:
                status = 'degraded'
            else:
                status = 'unhealthy'
            
            return {
                'component': component,
                'status': status,
                'success_rate': success_rate,
                'total_operations': health['total_operations'],
                'successful_operations': health['successful_operations'],
                'error_operations': health['error_operations'],
                'recent_error_count': recent_error_count,
                'last_activity': health['last_activity'].isoformat() if health['last_activity'] else None
            }
    
    def _periodic_cleanup(self) -> None:
        """Clean up old records and reset counters periodically"""
        current_time = time.time()
        
        # Only cleanup every 5 minutes
        if current_time - self.last_cleanup < 300:
            return
        
        self.last_cleanup = current_time
        
        try:
            # Clean up component errors (keep only recent ones)
            for component in list(self.component_errors.keys()):
                errors = self.component_errors[component]
                # Keep only last 50 errors per component
                if len(errors) > 50:
                    self.component_errors[component] = errors[-50:]
            
            # Update error counts to reflect current state
            self.error_counts.clear()
            self.severity_counts.clear()
            self.category_counts.clear()
            
            for error in self.errors:
                self.error_counts[error.component] += 1
                self.severity_counts[error.severity.value] += 1
                self.category_counts[error.category.value] += 1
            
            # Update success counts
            self.success_counts.clear()
            for success in self.successes:
                self.success_counts[success.component] += 1
                
        except Exception as e:
            self.logger.error(f"Error during cleanup: {str(e)}")
    
    def export_stats(self, filepath: str, component: Optional[str] = None,
                    time_window_hours: Optional[int] = None) -> bool:
        """
        Export error statistics to a JSON file
        
        Args:
            filepath: Path to save the stats file
            component: Filter by specific component (optional)
            time_window_hours: Only include errors from last N hours (optional)
            
        Returns:
            True if export successful, False otherwise
        """
        try:
            stats = self.get_error_stats(component, time_window_hours)
            
            with open(filepath, 'w') as f:
                json.dump(stats, f, indent=2, default=str)
            
            self.logger.info(f"Error statistics exported to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export stats: {str(e)}")
            return False
    
    def clear_stats(self, component: Optional[str] = None) -> None:
        """
        Clear error and success statistics
        
        Args:
            component: Clear stats for specific component only (optional)
        """
        with self._lock:
            if component:
                # Clear stats for specific component
                self.errors = deque([e for e in self.errors if e.component != component], 
                                  maxlen=self.max_error_history)
                self.successes = deque([s for s in self.successes if s.component != component],
                                     maxlen=self.max_success_history)
                
                # Clear component-specific counters
                if component in self.error_counts:
                    del self.error_counts[component]
                if component in self.success_counts:
                    del self.success_counts[component]
                if component in self.component_errors:
                    del self.component_errors[component]
                if component in self.component_health:
                    del self.component_health[component]
            else:
                # Clear all stats
                self.errors.clear()
                self.successes.clear()
                self.error_counts.clear()
                self.success_counts.clear()
                self.component_errors.clear()
                self.severity_counts.clear()
                self.category_counts.clear()
                self.component_health.clear()
            
            self.logger.info(f"Cleared stats for {'all components' if not component else component}")


# Global error handler instance
_global_error_handler: Optional[ErrorHandlingSystem] = None


def get_error_handler() -> ErrorHandlingSystem:
    """Get or create the global error handler instance"""
    global _global_error_handler
    if _global_error_handler is None:
        _global_error_handler = ErrorHandlingSystem()
    return _global_error_handler


def handle_error(component: str, error: Exception, 
                severity: ErrorSeverity, category: ErrorCategory) -> None:
    """
    Convenience function to handle errors using the global error handler
    
    Args:
        component: Name of the component where error occurred
        error: The exception that occurred
        severity: Severity level of the error
        category: Category/type of the error
    """
    get_error_handler().handle_error(component, error, severity, category)


def record_success(component: str) -> None:
    """
    Convenience function to record success using the global error handler
    
    Args:
        component: Name of the component that succeeded
    """
    get_error_handler().record_success(component)


def get_error_stats(component: Optional[str] = None, 
                   time_window_hours: Optional[int] = None) -> Dict[str, Any]:
    """
    Convenience function to get error stats using the global error handler
    
    Args:
        component: Filter by specific component (optional)
        time_window_hours: Only include errors from last N hours (optional)
        
    Returns:
        Dictionary containing error statistics
    """
    return get_error_handler().get_error_stats(component, time_window_hours)


def get_component_health(component: str) -> Dict[str, Any]:
    """
    Convenience function to get component health using the global error handler
    
    Args:
        component: Name of the component
        
    Returns:
        Dictionary containing component health information
    """
    return get_error_handler().get_component_health(component)


# Initialize global error handler
_global_error_handler = ErrorHandlingSystem()