#!/usr/bin/env python3
"""
Memory Management and Leak Prevention System
Monitors memory usage, prevents leaks, and provides memory optimization
"""

import gc
import psutil
import threading
import time
import weakref
from typing import Dict, List, Optional, Any, Callable
import tracemalloc
import resource
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging

@dataclass
class MemorySnapshot:
    timestamp: datetime
    total_memory_mb: float
    process_memory_mb: float
    heap_size_mb: float
    peak_memory_mb: float
    gc_stats: Dict[str, int]
    active_objects: int
    memory_leaks: List[str] = field(default_factory=list)

class MemoryLeak:
    def __init__(self, obj_type: str, count: int, size_mb: float, growth_rate: float):
        self.obj_type = obj_type
        self.count = count
        self.size_mb = size_mb
        self.growth_rate = growth_rate
        self.first_detected = datetime.now()
        self.last_updated = datetime.now()

class MemoryManager:
    """Advanced memory management and leak detection system"""
    
    def __init__(self, monitoring_interval: int = 30, leak_threshold_mb: float = 10.0):
        self.monitoring_interval = monitoring_interval
        self.leak_threshold_mb = leak_threshold_mb
        self.is_monitoring = False
        self.monitoring_thread = None
        
        # Memory tracking
        self.memory_history = deque(maxlen=1000)
        self.potential_leaks = {}
        self.object_registry = weakref.WeakSet()
        self.cleanup_callbacks = []
        
        # Performance metrics
        self.total_cleanups = 0
        self.bytes_freed = 0
        self.leak_detections = 0
        
        # Memory limits
        self.memory_limit_mb = 2048  # 2GB default limit
        self.warning_threshold = 0.8  # 80% of limit
        self.critical_threshold = 0.9  # 90% of limit
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Start memory profiling
        if not tracemalloc.is_tracing():
            tracemalloc.start(10)
    
    def start_monitoring(self):
        """Start continuous memory monitoring"""
        if self.is_monitoring:
            return
            
        self.is_monitoring = True
        self.monitoring_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitoring_thread.start()
        self.logger.info("Memory monitoring started")
    
    def stop_monitoring(self):
        """Stop memory monitoring"""
        self.is_monitoring = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)
        self.logger.info("Memory monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.is_monitoring:
            try:
                snapshot = self._take_snapshot()
                self.memory_history.append(snapshot)
                
                # Check for memory issues
                self._check_memory_limits(snapshot)
                self._detect_leaks()
                self._auto_cleanup()
                
            except Exception as e:
                self.logger.error(f"Error in memory monitoring: {e}")
            
            time.sleep(self.monitoring_interval)
    
    def _take_snapshot(self) -> MemorySnapshot:
        """Take a memory usage snapshot"""
        process = psutil.Process()
        memory_info = process.memory_info()
        
        # Get garbage collection stats
        gc_stats = {}
        for i, count in enumerate(gc.get_count()):
            gc_stats[f"gen_{i}"] = count
        gc_stats["collected"] = gc.collected
        
        # Get tracemalloc stats
        current, peak = tracemalloc.get_traced_memory()
        
        # Count active objects
        active_objects = len(gc.get_objects())
        
        return MemorySnapshot(
            timestamp=datetime.now(),
            total_memory_mb=psutil.virtual_memory().used / (1024**2),
            process_memory_mb=memory_info.rss / (1024**2),
            heap_size_mb=current / (1024**2),
            peak_memory_mb=peak / (1024**2),
            gc_stats=gc_stats,
            active_objects=active_objects
        )
    
    def _check_memory_limits(self, snapshot: MemorySnapshot):
        """Check if memory usage exceeds limits"""
        usage_ratio = snapshot.process_memory_mb / self.memory_limit_mb
        
        if usage_ratio > self.critical_threshold:
            self.logger.critical(f"Critical memory usage: {snapshot.process_memory_mb:.1f}MB ({usage_ratio:.1%})")
            self._emergency_cleanup()
        elif usage_ratio > self.warning_threshold:
            self.logger.warning(f"High memory usage: {snapshot.process_memory_mb:.1f}MB ({usage_ratio:.1%})")
            self._aggressive_cleanup()
    
    def _detect_leaks(self):
        """Detect potential memory leaks"""
        if len(self.memory_history) < 10:
            return
        
        # Analyze memory growth patterns
        recent_snapshots = list(self.memory_history)[-10:]
        memory_trend = []
        
        for i in range(1, len(recent_snapshots)):
            prev = recent_snapshots[i-1]
            curr = recent_snapshots[i]
            growth = curr.process_memory_mb - prev.process_memory_mb
            memory_trend.append(growth)
        
        # Check for consistent growth (potential leak)
        avg_growth = sum(memory_trend) / len(memory_trend)
        if avg_growth > self.leak_threshold_mb / 10:  # 1MB per check
            self._investigate_leak()
    
    def _investigate_leak(self):
        """Investigate potential memory leaks using tracemalloc"""
        try:
            snapshot = tracemalloc.take_snapshot()
            top_stats = snapshot.statistics('lineno')
            
            for stat in top_stats[:10]:
                size_mb = stat.size / (1024**2)
                if size_mb > 1.0:  # Report objects > 1MB
                    leak_info = f"Potential leak: {stat.traceback.format()} - {size_mb:.1f}MB"
                    self.logger.warning(leak_info)
                    self.leak_detections += 1
        except Exception as e:
            self.logger.error(f"Error investigating leak: {e}")
    
    def _auto_cleanup(self):
        """Perform automatic cleanup"""
        try:
            # Force garbage collection
            collected = gc.collect()
            if collected > 0:
                self.logger.debug(f"Garbage collected {collected} objects")
                self.total_cleanups += 1
            
            # Run registered cleanup callbacks
            for callback in self.cleanup_callbacks:
                try:
                    callback()
                except Exception as e:
                    self.logger.error(f"Error in cleanup callback: {e}")
                    
        except Exception as e:
            self.logger.error(f"Error in auto cleanup: {e}")
    
    def _aggressive_cleanup(self):
        """Aggressive cleanup for high memory usage"""
        self.logger.info("Performing aggressive cleanup")
        
        # Multiple GC passes
        for _ in range(3):
            collected = gc.collect()
            if collected == 0:
                break
        
        # Clear caches if available
        if hasattr(sys, '_clear_type_cache'):
            sys._clear_type_cache()
        
        # Clear tracemalloc snapshots (keep recent ones)
        if len(self.memory_history) > 100:
            # Keep only last 50 snapshots
            recent = list(self.memory_history)[-50:]
            self.memory_history.clear()
            self.memory_history.extend(recent)
    
    def _emergency_cleanup(self):
        """Emergency cleanup for critical memory usage"""
        self.logger.critical("Performing emergency cleanup")
        
        # All cleanup strategies
        self._aggressive_cleanup()
        
        # Clear object registry
        self.object_registry.clear()
        
        # Clear potential leaks tracking
        self.potential_leaks.clear()
        
        # Force immediate cleanup callbacks
        for callback in self.cleanup_callbacks:
            try:
                callback()
            except:
                pass  # Ignore errors during emergency
    
    def register_cleanup_callback(self, callback: Callable[[], None]):
        """Register a cleanup callback"""
        self.cleanup_callbacks.append(callback)
    
    def track_object(self, obj: Any):
        """Track an object for cleanup"""
        self.object_registry.add(obj)
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get current memory statistics"""
        if not self.memory_history:
            return {}
        
        latest = self.memory_history[-1]
        
        # Calculate trends
        if len(self.memory_history) >= 2:
            prev = self.memory_history[-2]
            memory_trend = latest.process_memory_mb - prev.process_memory_mb
        else:
            memory_trend = 0.0
        
        return {
            'current_memory_mb': latest.process_memory_mb,
            'peak_memory_mb': latest.peak_memory_mb,
            'heap_size_mb': latest.heap_size_mb,
            'memory_limit_mb': self.memory_limit_mb,
            'usage_percentage': (latest.process_memory_mb / self.memory_limit_mb) * 100,
            'memory_trend_mb': memory_trend,
            'active_objects': latest.active_objects,
            'total_cleanups': self.total_cleanups,
            'leak_detections': self.leak_detections,
            'monitoring_active': self.is_monitoring,
            'gc_stats': latest.gc_stats
        }
    
    def set_memory_limit(self, limit_mb: float):
        """Set memory usage limit"""
        self.memory_limit_mb = limit_mb
        self.logger.info(f"Memory limit set to {limit_mb}MB")
    
    def force_cleanup(self) -> Dict[str, int]:
        """Force immediate cleanup and return stats"""
        before_objects = len(gc.get_objects())
        before_memory = psutil.Process().memory_info().rss
        
        # Perform cleanup
        collected = gc.collect()
        
        after_objects = len(gc.get_objects())
        after_memory = psutil.Process().memory_info().rss
        
        freed_bytes = before_memory - after_memory
        self.bytes_freed += max(0, freed_bytes)
        
        return {
            'objects_before': before_objects,
            'objects_after': after_objects,
            'objects_collected': collected,
            'memory_freed_mb': max(0, freed_bytes) / (1024**2)
        }
    
    def get_top_memory_consumers(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get top memory consuming objects/lines"""
        try:
            snapshot = tracemalloc.take_snapshot()
            top_stats = snapshot.statistics('lineno')
            
            consumers = []
            for stat in top_stats[:limit]:
                consumers.append({
                    'filename': stat.traceback.filename,
                    'line_number': stat.traceback.lineno,
                    'size_mb': stat.size / (1024**2),
                    'count': stat.count
                })
            
            return consumers
        except Exception as e:
            self.logger.error(f"Error getting memory consumers: {e}")
            return []
    
    def generate_memory_report(self) -> str:
        """Generate comprehensive memory report"""
        stats = self.get_memory_stats()
        consumers = self.get_top_memory_consumers()
        
        report = f"""
=== MEMORY MANAGEMENT REPORT ===
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Current Memory Usage:
- Process Memory: {stats.get('current_memory_mb', 0):.1f} MB
- Peak Memory: {stats.get('peak_memory_mb', 0):.1f} MB  
- Heap Size: {stats.get('heap_size_mb', 0):.1f} MB
- Usage: {stats.get('usage_percentage', 0):.1f}% of {stats.get('memory_limit_mb', 0)} MB limit

Performance:
- Active Objects: {stats.get('active_objects', 0):,}
- Total Cleanups: {stats.get('total_cleanups', 0)}
- Leak Detections: {stats.get('leak_detections', 0)}
- Memory Trend: {stats.get('memory_trend_mb', 0):+.1f} MB

Top Memory Consumers:
"""
        for i, consumer in enumerate(consumers[:5], 1):
            report += f"{i}. {consumer['filename']}:{consumer['line_number']} - {consumer['size_mb']:.1f} MB\n"
        
        return report

# Global memory manager instance
memory_manager = MemoryManager()

def initialize_memory_management(
    monitoring_interval: int = 30,
    memory_limit_mb: float = 2048,
    auto_start: bool = True
) -> MemoryManager:
    """Initialize memory management system"""
    global memory_manager
    
    memory_manager = MemoryManager(
        monitoring_interval=monitoring_interval,
        leak_threshold_mb=memory_limit_mb * 0.01  # 1% of limit
    )
    memory_manager.set_memory_limit(memory_limit_mb)
    
    if auto_start:
        memory_manager.start_monitoring()
    
    return memory_manager

def cleanup_decorator(func):
    """Decorator to automatically cleanup after function execution"""
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            # Lightweight cleanup after function
            if memory_manager.is_monitoring:
                gc.collect()
        return wrapper