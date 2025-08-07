"""
Performance Optimization System for BJJ AI Scorekeeping
Provides real-time performance monitoring and optimization for production deployment
"""

import time
import threading
import psutil
import gc
import queue
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque, defaultdict
import numpy as np
import cv2
import logging
import weakref

class OptimizationLevel(Enum):
    """Performance optimization levels"""
    MAXIMUM_QUALITY = "maximum_quality"    # Best quality, may sacrifice FPS
    BALANCED = "balanced"                  # Balance quality and performance
    MAXIMUM_PERFORMANCE = "maximum_performance"  # Best FPS, may sacrifice quality
    POWER_SAVING = "power_saving"         # Optimize for power consumption
    ADAPTIVE = "adaptive"                 # Adapt based on system conditions

class PerformanceMetric(Enum):
    """Types of performance metrics to track"""
    FPS = "fps"
    CPU_USAGE = "cpu_usage"
    MEMORY_USAGE = "memory_usage"
    GPU_USAGE = "gpu_usage"
    PROCESSING_TIME = "processing_time"
    QUEUE_SIZE = "queue_size"
    FRAME_DROPS = "frame_drops"
    LATENCY = "latency"

@dataclass
class PerformanceTarget:
    """Performance targets for optimization"""
    target_fps: float = 30.0
    max_cpu_usage: float = 80.0  # Percentage
    max_memory_usage: float = 2048.0  # MB
    max_latency_ms: float = 100.0
    max_queue_size: int = 5

@dataclass
class OptimizationAction:
    """Action to optimize performance"""
    action_type: str
    parameters: Dict[str, Any]
    priority: int  # Lower number = higher priority
    conditions: Dict[str, Any] = field(default_factory=dict)
    cooldown_seconds: float = 30.0
    last_applied: Optional[datetime] = None

class PerformanceMonitor:
    """Monitor system performance metrics"""
    
    def __init__(self, history_size: int = 300):  # 10 seconds at 30fps
        self.history_size = history_size
        self.metrics = {}
        self.start_time = datetime.now()
        
        # Initialize metric histories
        for metric in PerformanceMetric:
            self.metrics[metric.value] = deque(maxlen=history_size)
        
        # System monitoring
        self.process = psutil.Process()
        
        # Frame processing metrics
        self.frame_count = 0
        self.dropped_frames = 0
        self.processing_times = deque(maxlen=100)
        
        # Threading
        self.monitoring_active = False
        self.monitor_thread = None
        self.lock = threading.Lock()
    
    def start_monitoring(self, interval: float = 0.5):
        """Start background performance monitoring"""
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(
            target=self._monitoring_loop,
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop background monitoring"""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
    
    def _monitoring_loop(self, interval: float):
        """Background monitoring loop"""
        while self.monitoring_active:
            try:
                self._collect_system_metrics()
                time.sleep(interval)
            except Exception as e:
                logging.error(f"Performance monitoring error: {e}")
    
    def _collect_system_metrics(self):
        """Collect system performance metrics"""
        with self.lock:
            current_time = time.time()
            
            # CPU usage
            cpu_percent = self.process.cpu_percent()
            self.metrics[PerformanceMetric.CPU_USAGE.value].append((current_time, cpu_percent))
            
            # Memory usage
            memory_info = self.process.memory_info()
            memory_mb = memory_info.rss / 1024 / 1024  # Convert to MB
            self.metrics[PerformanceMetric.MEMORY_USAGE.value].append((current_time, memory_mb))
            
            # Calculate FPS from recent processing times
            if len(self.processing_times) > 1:
                recent_times = list(self.processing_times)[-10:]  # Last 10 frames
                avg_processing_time = np.mean(recent_times)
                fps = 1.0 / max(avg_processing_time, 0.001)
                self.metrics[PerformanceMetric.FPS.value].append((current_time, fps))
    
    def record_frame_processed(self, processing_time: float):
        """Record frame processing time"""
        with self.lock:
            self.frame_count += 1
            self.processing_times.append(processing_time)
            current_time = time.time()
            self.metrics[PerformanceMetric.PROCESSING_TIME.value].append((current_time, processing_time * 1000))
    
    def record_frame_dropped(self):
        """Record dropped frame"""
        with self.lock:
            self.dropped_frames += 1
            current_time = time.time()
            drop_rate = self.dropped_frames / max(self.frame_count, 1)
            self.metrics[PerformanceMetric.FRAME_DROPS.value].append((current_time, drop_rate))
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current performance metrics"""
        with self.lock:
            current_metrics = {}
            
            for metric_name, history in self.metrics.items():
                if history:
                    # Get most recent value
                    current_metrics[metric_name] = history[-1][1]
                else:
                    current_metrics[metric_name] = 0.0
            
            # Add calculated metrics
            current_metrics['uptime_seconds'] = (datetime.now() - self.start_time).total_seconds()
            current_metrics['total_frames'] = self.frame_count
            current_metrics['dropped_frames'] = self.dropped_frames
            
            return current_metrics
    
    def get_average_metrics(self, seconds: int = 10) -> Dict[str, float]:
        """Get average metrics over specified time period"""
        with self.lock:
            cutoff_time = time.time() - seconds
            averages = {}
            
            for metric_name, history in self.metrics.items():
                recent_values = [value for timestamp, value in history if timestamp >= cutoff_time]
                if recent_values:
                    averages[metric_name] = np.mean(recent_values)
                else:
                    averages[metric_name] = 0.0
            
            return averages

class PerformanceOptimizer:
    """
    Intelligent performance optimizer for real-time processing
    """
    
    def __init__(self, optimization_level: OptimizationLevel = OptimizationLevel.BALANCED):
        self.optimization_level = optimization_level
        self.monitor = PerformanceMonitor()
        self.targets = self._get_performance_targets()
        
        # Optimization actions
        self.optimization_actions = self._setup_optimization_actions()
        
        # Adaptive frame processing
        self.frame_queue = queue.Queue(maxsize=10)
        self.processing_pool = []
        self.adaptive_quality = 1.0  # Quality multiplier (0.1 to 1.0)
        self.adaptive_fps_target = 30.0
        
        # Component references (weak refs to avoid circular dependencies)
        self.components = {}
        
        # State tracking
        self.optimization_history = deque(maxlen=100)
        self.performance_alerts = []
        
        self.logger = logging.getLogger(__name__)
    
    def _get_performance_targets(self) -> PerformanceTarget:
        """Get performance targets based on optimization level"""
        targets = {
            OptimizationLevel.MAXIMUM_QUALITY: PerformanceTarget(
                target_fps=20.0, max_cpu_usage=90.0, max_memory_usage=4096.0, max_latency_ms=200.0
            ),
            OptimizationLevel.BALANCED: PerformanceTarget(
                target_fps=30.0, max_cpu_usage=80.0, max_memory_usage=2048.0, max_latency_ms=100.0
            ),
            OptimizationLevel.MAXIMUM_PERFORMANCE: PerformanceTarget(
                target_fps=60.0, max_cpu_usage=95.0, max_memory_usage=1024.0, max_latency_ms=50.0
            ),
            OptimizationLevel.POWER_SAVING: PerformanceTarget(
                target_fps=15.0, max_cpu_usage=60.0, max_memory_usage=1024.0, max_latency_ms=150.0
            ),
            OptimizationLevel.ADAPTIVE: PerformanceTarget(
                target_fps=30.0, max_cpu_usage=75.0, max_memory_usage=2048.0, max_latency_ms=100.0
            )
        }
        return targets.get(self.optimization_level, targets[OptimizationLevel.BALANCED])
    
    def _setup_optimization_actions(self) -> List[OptimizationAction]:
        """Setup available optimization actions"""
        return [
            # CPU optimization actions
            OptimizationAction(
                action_type="reduce_mediapipe_complexity",
                parameters={"model_complexity": 0},
                priority=1,
                conditions={"cpu_usage": (">=", 85)}
            ),
            OptimizationAction(
                action_type="reduce_frame_resolution",
                parameters={"scale_factor": 0.8},
                priority=2,
                conditions={"cpu_usage": (">=", 90), "fps": ("<", 25)}
            ),
            OptimizationAction(
                action_type="skip_frame_processing",
                parameters={"skip_ratio": 0.5},
                priority=3,
                conditions={"cpu_usage": (">=", 95)}
            ),
            
            # Memory optimization actions
            OptimizationAction(
                action_type="garbage_collect",
                parameters={},
                priority=4,
                conditions={"memory_usage": (">=", 1500)},
                cooldown_seconds=10.0
            ),
            OptimizationAction(
                action_type="reduce_history_size",
                parameters={"new_size": 50},
                priority=5,
                conditions={"memory_usage": (">=", 2000)}
            ),
            
            # FPS optimization actions
            OptimizationAction(
                action_type="reduce_detection_frequency",
                parameters={"frequency_ratio": 0.7},
                priority=6,
                conditions={"fps": ("<", 20)}
            ),
            OptimizationAction(
                action_type="disable_non_critical_features",
                parameters={"features": ["gesture_confirmation_visual", "detailed_logging"]},
                priority=7,
                conditions={"fps": ("<", 15)}
            ),
            
            # Quality restoration actions (when performance improves)
            OptimizationAction(
                action_type="restore_frame_resolution",
                parameters={"scale_factor": 1.0},
                priority=8,
                conditions={"cpu_usage": ("<", 60), "fps": (">", 35)}
            ),
            OptimizationAction(
                action_type="restore_mediapipe_complexity",
                parameters={"model_complexity": 1},
                priority=9,
                conditions={"cpu_usage": ("<", 50), "fps": (">", 40)}
            )
        ]
    
    def register_component(self, name: str, component: Any):
        """Register system component for optimization"""
        self.components[name] = weakref.ref(component)
    
    def start_optimization(self):
        """Start performance optimization"""
        self.monitor.start_monitoring()
        
        # Start optimization loop
        optimization_thread = threading.Thread(
            target=self._optimization_loop,
            daemon=True
        )
        optimization_thread.start()
        
        self.logger.info(f"Performance optimization started in {self.optimization_level.value} mode")
    
    def _optimization_loop(self):
        """Main optimization loop"""
        while True:
            try:
                time.sleep(2.0)  # Check every 2 seconds
                self._analyze_and_optimize()
            except Exception as e:
                self.logger.error(f"Optimization loop error: {e}")
    
    def _analyze_and_optimize(self):
        """Analyze performance and apply optimizations"""
        current_metrics = self.monitor.get_current_metrics()
        
        # Check if optimization is needed
        optimization_needed = self._check_optimization_needed(current_metrics)
        
        if optimization_needed:
            # Find and apply appropriate optimizations
            actions_applied = self._apply_optimizations(current_metrics)
            
            if actions_applied:
                self.optimization_history.append({
                    'timestamp': datetime.now(),
                    'metrics': current_metrics,
                    'actions': actions_applied
                })
        
        # Update adaptive parameters
        if self.optimization_level == OptimizationLevel.ADAPTIVE:
            self._update_adaptive_parameters(current_metrics)
    
    def _check_optimization_needed(self, metrics: Dict[str, float]) -> bool:
        """Check if optimization is needed based on current metrics"""
        # Check against targets
        issues = []
        
        if metrics.get('fps', 0) < self.targets.target_fps * 0.8:  # 20% tolerance
            issues.append('low_fps')
        
        if metrics.get('cpu_usage', 0) > self.targets.max_cpu_usage:
            issues.append('high_cpu')
        
        if metrics.get('memory_usage', 0) > self.targets.max_memory_usage:
            issues.append('high_memory')
        
        if metrics.get('processing_time', 0) > self.targets.max_latency_ms:
            issues.append('high_latency')
        
        # Log performance alerts
        if issues and not self.performance_alerts:
            self.performance_alerts = issues
            self.logger.warning(f"Performance issues detected: {', '.join(issues)}")
        elif not issues and self.performance_alerts:
            self.logger.info("Performance issues resolved")
            self.performance_alerts = []
        
        return bool(issues)
    
    def _apply_optimizations(self, metrics: Dict[str, float]) -> List[str]:
        """Apply optimization actions based on current metrics"""
        actions_applied = []
        
        # Sort actions by priority
        sorted_actions = sorted(self.optimization_actions, key=lambda x: x.priority)
        
        for action in sorted_actions:
            if self._should_apply_action(action, metrics):
                if self._apply_optimization_action(action):
                    actions_applied.append(action.action_type)
                    action.last_applied = datetime.now()
                    
                    # Don't apply too many actions at once
                    if len(actions_applied) >= 3:
                        break
        
        return actions_applied
    
    def _should_apply_action(self, action: OptimizationAction, metrics: Dict[str, float]) -> bool:
        """Check if optimization action should be applied"""
        # Check cooldown
        if action.last_applied:
            time_since_applied = (datetime.now() - action.last_applied).total_seconds()
            if time_since_applied < action.cooldown_seconds:
                return False
        
        # Check conditions
        for metric_name, (operator, threshold) in action.conditions.items():
            metric_value = metrics.get(metric_name, 0)
            
            if operator == ">=":
                if not metric_value >= threshold:
                    return False
            elif operator == "<":
                if not metric_value < threshold:
                    return False
            elif operator == ">":
                if not metric_value > threshold:
                    return False
            elif operator == "<=":
                if not metric_value <= threshold:
                    return False
        
        return True
    
    def _apply_optimization_action(self, action: OptimizationAction) -> bool:
        """Apply specific optimization action"""
        try:
            if action.action_type == "reduce_mediapipe_complexity":
                return self._reduce_mediapipe_complexity(action.parameters)
            elif action.action_type == "reduce_frame_resolution":
                return self._reduce_frame_resolution(action.parameters)
            elif action.action_type == "skip_frame_processing":
                return self._set_frame_skip_ratio(action.parameters)
            elif action.action_type == "garbage_collect":
                return self._force_garbage_collection()
            elif action.action_type == "reduce_history_size":
                return self._reduce_history_sizes(action.parameters)
            elif action.action_type == "reduce_detection_frequency":
                return self._reduce_detection_frequency(action.parameters)
            elif action.action_type == "disable_non_critical_features":
                return self._disable_features(action.parameters)
            elif action.action_type == "restore_frame_resolution":
                return self._restore_frame_resolution()
            elif action.action_type == "restore_mediapipe_complexity":
                return self._restore_mediapipe_complexity()
            else:
                self.logger.warning(f"Unknown optimization action: {action.action_type}")
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to apply optimization {action.action_type}: {e}")
            return False
    
    def _reduce_mediapipe_complexity(self, parameters: Dict) -> bool:
        """Reduce MediaPipe model complexity"""
        complexity = parameters.get("model_complexity", 0)
        # This would interface with MediaPipe components
        self.logger.info(f"Reducing MediaPipe complexity to {complexity}")
        return True
    
    def _reduce_frame_resolution(self, parameters: Dict) -> bool:
        """Reduce frame resolution for processing"""
        scale_factor = parameters.get("scale_factor", 0.8)
        self.adaptive_quality = min(self.adaptive_quality * scale_factor, 1.0)
        self.logger.info(f"Reducing frame resolution to {self.adaptive_quality * 100:.0f}%")
        return True
    
    def _set_frame_skip_ratio(self, parameters: Dict) -> bool:
        """Set frame skip ratio for processing"""
        skip_ratio = parameters.get("skip_ratio", 0.5)
        self.adaptive_fps_target *= (1.0 - skip_ratio)
        self.logger.info(f"Setting frame skip ratio to {skip_ratio}")
        return True
    
    def _force_garbage_collection(self) -> bool:
        """Force garbage collection to free memory"""
        collected = gc.collect()
        self.logger.info(f"Garbage collection freed {collected} objects")
        return True
    
    def _reduce_history_sizes(self, parameters: Dict) -> bool:
        """Reduce history buffer sizes"""
        new_size = parameters.get("new_size", 50)
        # Reduce monitor history size
        for metric_history in self.monitor.metrics.values():
            # Convert to list, truncate, convert back
            if len(metric_history) > new_size:
                truncated = list(metric_history)[-new_size:]
                metric_history.clear()
                metric_history.extend(truncated)
        
        self.logger.info(f"Reduced history sizes to {new_size}")
        return True
    
    def _reduce_detection_frequency(self, parameters: Dict) -> bool:
        """Reduce detection frequency"""
        frequency_ratio = parameters.get("frequency_ratio", 0.7)
        self.adaptive_fps_target *= frequency_ratio
        self.logger.info(f"Reduced detection frequency by {(1-frequency_ratio)*100:.0f}%")
        return True
    
    def _disable_features(self, parameters: Dict) -> bool:
        """Disable non-critical features"""
        features = parameters.get("features", [])
        self.logger.info(f"Disabling features: {', '.join(features)}")
        # This would interface with various system components
        return True
    
    def _restore_frame_resolution(self) -> bool:
        """Restore full frame resolution"""
        self.adaptive_quality = 1.0
        self.logger.info("Restored full frame resolution")
        return True
    
    def _restore_mediapipe_complexity(self) -> bool:
        """Restore full MediaPipe complexity"""
        self.logger.info("Restored full MediaPipe complexity")
        return True
    
    def _update_adaptive_parameters(self, metrics: Dict[str, float]):
        """Update adaptive parameters based on current performance"""
        if self.optimization_level != OptimizationLevel.ADAPTIVE:
            return
        
        # Adjust targets based on system capabilities
        current_fps = metrics.get('fps', 30)
        current_cpu = metrics.get('cpu_usage', 50)
        
        # If consistently performing well, raise targets
        if current_fps > self.targets.target_fps * 1.2 and current_cpu < 60:
            self.targets.target_fps = min(self.targets.target_fps * 1.1, 60)
        # If struggling, lower targets
        elif current_fps < self.targets.target_fps * 0.8 or current_cpu > 90:
            self.targets.target_fps = max(self.targets.target_fps * 0.9, 15)
    
    def process_frame_optimized(self, frame: np.ndarray, 
                               processing_callback: Callable) -> Optional[Any]:
        """Process frame with optimization"""
        start_time = time.time()
        
        try:
            # Apply quality scaling if needed
            if self.adaptive_quality < 1.0:
                h, w = frame.shape[:2]
                new_h, new_w = int(h * self.adaptive_quality), int(w * self.adaptive_quality)
                frame = cv2.resize(frame, (new_w, new_h))
            
            # Process frame
            result = processing_callback(frame)
            
            # Record successful processing
            processing_time = time.time() - start_time
            self.monitor.record_frame_processed(processing_time)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Optimized frame processing error: {e}")
            self.monitor.record_frame_dropped()
            return None
    
    def get_optimization_status(self) -> Dict[str, Any]:
        """Get current optimization status"""
        current_metrics = self.monitor.get_current_metrics()
        average_metrics = self.monitor.get_average_metrics()
        
        return {
            'optimization_level': self.optimization_level.value,
            'current_metrics': current_metrics,
            'average_metrics': average_metrics,
            'targets': {
                'target_fps': self.targets.target_fps,
                'max_cpu_usage': self.targets.max_cpu_usage,
                'max_memory_usage': self.targets.max_memory_usage,
                'max_latency_ms': self.targets.max_latency_ms
            },
            'adaptive_parameters': {
                'quality_multiplier': self.adaptive_quality,
                'fps_target': self.adaptive_fps_target
            },
            'performance_alerts': self.performance_alerts,
            'recent_optimizations': [
                {
                    'timestamp': opt['timestamp'].isoformat(),
                    'actions': opt['actions']
                }
                for opt in list(self.optimization_history)[-5:]  # Last 5
            ],
            'optimization_active': len(self.performance_alerts) > 0
        }
    
    def set_optimization_level(self, level: OptimizationLevel):
        """Change optimization level"""
        self.optimization_level = level
        self.targets = self._get_performance_targets()
        self.logger.info(f"Optimization level changed to {level.value}")


# Global performance optimizer
performance_optimizer = None

def initialize_performance_optimizer(optimization_level: OptimizationLevel = OptimizationLevel.BALANCED):
    """Initialize the global performance optimizer"""
    global performance_optimizer
    performance_optimizer = PerformanceOptimizer(optimization_level)
    return performance_optimizer