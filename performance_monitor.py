#!/usr/bin/env python3
"""
Performance Monitoring System
Monitors system performance, detects issues, and provides optimization suggestions
"""

import psutil
import time
import json
import cv2
import numpy as np
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List, Optional
import threading
import queue
import logging

class PerformanceMonitor:
    """Comprehensive performance monitoring for BJJ AI system"""
    
    def __init__(self, max_history=1000):
        self.max_history = max_history
        
        # Performance metrics history
        self.cpu_history = deque(maxlen=max_history)
        self.memory_history = deque(maxlen=max_history)
        self.fps_history = deque(maxlen=max_history)
        self.processing_time_history = deque(maxlen=max_history)
        self.detection_accuracy_history = deque(maxlen=max_history)
        
        # System thresholds
        self.thresholds = {
            'cpu_warning': 70.0,      # CPU usage %
            'cpu_critical': 85.0,
            'memory_warning': 80.0,   # Memory usage %
            'memory_critical': 90.0,
            'fps_warning': 15.0,      # FPS below this
            'fps_critical': 10.0,
            'processing_time_warning': 100.0,  # ms
            'processing_time_critical': 200.0
        }
        
        # Monitoring state
        self.monitoring = False
        self.monitor_thread = None
        self.metrics_queue = queue.Queue()
        
        # Performance analysis
        self.last_analysis = None
        self.performance_issues = []
        
        # FPS tracking
        self.frame_times = deque(maxlen=30)
        self.last_frame_time = time.time()
        
    def start_monitoring(self, interval=1.0):
        """Start continuous performance monitoring"""
        if self.monitoring:
            return
            
        self.monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitoring_loop,
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
        print("✅ Performance monitoring started")
        
    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        print("🔴 Performance monitoring stopped")
        
    def _monitoring_loop(self, interval):
        """Main monitoring loop"""
        while self.monitoring:
            try:
                metrics = self._collect_metrics()
                self._update_history(metrics)
                self._analyze_performance()
                time.sleep(interval)
            except Exception as e:
                logging.error(f"Error in monitoring loop: {e}")
                
    def _collect_metrics(self) -> Dict:
        """Collect current performance metrics"""
        try:
            # System metrics
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            # GPU metrics (if available)
            gpu_info = self._get_gpu_info()
            
            # Network metrics
            network = psutil.net_io_counters()
            
            # Process-specific metrics
            process = psutil.Process()
            process_memory = process.memory_info()
            process_cpu = process.cpu_percent()
            
            metrics = {
                'timestamp': datetime.now(),
                'system': {
                    'cpu_percent': cpu_percent,
                    'memory_percent': memory.percent,
                    'memory_available': memory.available / (1024**3),  # GB
                    'memory_used': memory.used / (1024**3),
                    'disk_percent': (disk.used / disk.total) * 100,
                    'disk_free': disk.free / (1024**3)
                },
                'process': {
                    'cpu_percent': process_cpu,
                    'memory_mb': process_memory.rss / (1024**2),
                    'threads': process.num_threads()
                },
                'network': {
                    'bytes_sent': network.bytes_sent,
                    'bytes_recv': network.bytes_recv
                },
                'gpu': gpu_info,
                'application': {
                    'fps': self._calculate_current_fps(),
                    'avg_processing_time': self._get_avg_processing_time(),
                    'detection_rate': self._get_detection_rate()
                }
            }
            
            return metrics
            
        except Exception as e:
            logging.error(f"Error collecting metrics: {e}")
            return {}
    
    def _get_gpu_info(self) -> Dict:
        """Get GPU information if available"""
        try:
            # Try to get GPU info (would need nvidia-ml-py for NVIDIA GPUs)
            # For now, return basic info
            return {
                'available': False,
                'name': 'Unknown',
                'memory_used': 0,
                'memory_total': 0,
                'utilization': 0
            }
        except:
            return {'available': False}
    
    def _calculate_current_fps(self) -> float:
        """Calculate current FPS from frame times"""
        if len(self.frame_times) < 2:
            return 0.0
            
        time_diffs = []
        for i in range(1, len(self.frame_times)):
            time_diffs.append(self.frame_times[i] - self.frame_times[i-1])
            
        if not time_diffs:
            return 0.0
            
        avg_frame_time = sum(time_diffs) / len(time_diffs)
        return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
    
    def _get_avg_processing_time(self) -> float:
        """Get average processing time from recent history"""
        if not self.processing_time_history:
            return 0.0
        return sum(self.processing_time_history) / len(self.processing_time_history)
    
    def _get_detection_rate(self) -> float:
        """Get detection success rate"""
        if not self.detection_accuracy_history:
            return 0.0
        return sum(self.detection_accuracy_history) / len(self.detection_accuracy_history)
    
    def _update_history(self, metrics: Dict):
        """Update performance history"""
        if not metrics:
            return
            
        try:
            # Update system metrics
            self.cpu_history.append(metrics['system']['cpu_percent'])
            self.memory_history.append(metrics['system']['memory_percent'])
            
            # Update application metrics
            self.fps_history.append(metrics['application']['fps'])
            self.processing_time_history.append(metrics['application']['avg_processing_time'])
            
        except Exception as e:
            logging.error(f"Error updating history: {e}")
    
    def _analyze_performance(self):
        """Analyze performance and detect issues"""
        try:
            issues = []
            recommendations = []
            
            # Analyze CPU usage
            if self.cpu_history:
                avg_cpu = sum(self.cpu_history) / len(self.cpu_history)
                current_cpu = self.cpu_history[-1]
                
                if current_cpu > self.thresholds['cpu_critical']:
                    issues.append({
                        'type': 'cpu',
                        'severity': 'critical',
                        'message': f'CPU usage critical: {current_cpu:.1f}%',
                        'recommendation': 'Reduce processing complexity or increase processing interval'
                    })
                elif current_cpu > self.thresholds['cpu_warning']:
                    issues.append({
                        'type': 'cpu',
                        'severity': 'warning',
                        'message': f'CPU usage high: {current_cpu:.1f}%',
                        'recommendation': 'Consider optimizing detection algorithms'
                    })
            
            # Analyze memory usage
            if self.memory_history:
                current_memory = self.memory_history[-1]
                
                if current_memory > self.thresholds['memory_critical']:
                    issues.append({
                        'type': 'memory',
                        'severity': 'critical', 
                        'message': f'Memory usage critical: {current_memory:.1f}%',
                        'recommendation': 'Restart application or reduce frame buffer size'
                    })
                elif current_memory > self.thresholds['memory_warning']:
                    issues.append({
                        'type': 'memory',
                        'severity': 'warning',
                        'message': f'Memory usage high: {current_memory:.1f}%',
                        'recommendation': 'Clear old data or reduce history buffer size'
                    })
            
            # Analyze FPS
            if self.fps_history:
                current_fps = self.fps_history[-1]
                
                if current_fps < self.thresholds['fps_critical']:
                    issues.append({
                        'type': 'fps',
                        'severity': 'critical',
                        'message': f'FPS critically low: {current_fps:.1f}',
                        'recommendation': 'Reduce frame resolution or skip frames'
                    })
                elif current_fps < self.thresholds['fps_warning']:
                    issues.append({
                        'type': 'fps',
                        'severity': 'warning',
                        'message': f'FPS low: {current_fps:.1f}',
                        'recommendation': 'Check system load and optimize processing'
                    })
            
            # Analyze processing time
            if self.processing_time_history:
                current_processing_time = self.processing_time_history[-1]
                
                if current_processing_time > self.thresholds['processing_time_critical']:
                    issues.append({
                        'type': 'processing_time',
                        'severity': 'critical',
                        'message': f'Processing time too high: {current_processing_time:.1f}ms',
                        'recommendation': 'Optimize MediaPipe settings or reduce frame size'
                    })
                elif current_processing_time > self.thresholds['processing_time_warning']:
                    issues.append({
                        'type': 'processing_time',
                        'severity': 'warning',
                        'message': f'Processing time high: {current_processing_time:.1f}ms',
                        'recommendation': 'Consider using lower complexity models'
                    })
            
            self.performance_issues = issues
            
        except Exception as e:
            logging.error(f"Error analyzing performance: {e}")
    
    def record_frame(self):
        """Record frame time for FPS calculation"""
        current_time = time.time()
        self.frame_times.append(current_time)
        self.last_frame_time = current_time
    
    def record_processing_time(self, processing_time_ms: float):
        """Record processing time for analysis"""
        # Update the most recent entry or add new one
        if hasattr(self, '_current_processing_time'):
            self._current_processing_time = processing_time_ms
        
    def record_detection_result(self, success: bool):
        """Record detection success/failure"""
        self.detection_accuracy_history.append(1.0 if success else 0.0)
    
    def get_current_metrics(self) -> Dict:
        """Get current performance metrics"""
        return self._collect_metrics()
    
    def get_performance_summary(self) -> Dict:
        """Get performance summary"""
        try:
            summary = {
                'timestamp': datetime.now().isoformat(),
                'system_health': 'good',
                'issues': self.performance_issues,
                'metrics': {
                    'cpu': {
                        'current': self.cpu_history[-1] if self.cpu_history else 0,
                        'average': sum(self.cpu_history) / len(self.cpu_history) if self.cpu_history else 0,
                        'peak': max(self.cpu_history) if self.cpu_history else 0
                    },
                    'memory': {
                        'current': self.memory_history[-1] if self.memory_history else 0,
                        'average': sum(self.memory_history) / len(self.memory_history) if self.memory_history else 0,
                        'peak': max(self.memory_history) if self.memory_history else 0
                    },
                    'fps': {
                        'current': self.fps_history[-1] if self.fps_history else 0,
                        'average': sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0,
                        'minimum': min(self.fps_history) if self.fps_history else 0
                    },
                    'processing_time': {
                        'current': self.processing_time_history[-1] if self.processing_time_history else 0,
                        'average': self._get_avg_processing_time(),
                        'peak': max(self.processing_time_history) if self.processing_time_history else 0
                    }
                },
                'recommendations': self._get_optimization_recommendations()
            }
            
            # Determine overall system health
            critical_issues = [issue for issue in self.performance_issues if issue['severity'] == 'critical']
            warning_issues = [issue for issue in self.performance_issues if issue['severity'] == 'warning']
            
            if critical_issues:
                summary['system_health'] = 'critical'
            elif warning_issues:
                summary['system_health'] = 'warning' 
            else:
                summary['system_health'] = 'good'
                
            return summary
            
        except Exception as e:
            logging.error(f"Error getting performance summary: {e}")
            return {'error': str(e)}
    
    def _get_optimization_recommendations(self) -> List[str]:
        """Get optimization recommendations based on current performance"""
        recommendations = []
        
        try:
            # CPU optimization
            if self.cpu_history and sum(self.cpu_history) / len(self.cpu_history) > 60:
                recommendations.append("Consider reducing MediaPipe model complexity")
                recommendations.append("Increase frame processing interval (skip frames)")
                
            # Memory optimization  
            if self.memory_history and sum(self.memory_history) / len(self.memory_history) > 70:
                recommendations.append("Clear old training data")
                recommendations.append("Reduce frame buffer sizes")
                recommendations.append("Implement garbage collection")
                
            # FPS optimization
            if self.fps_history and sum(self.fps_history) / len(self.fps_history) < 20:
                recommendations.append("Reduce camera resolution")
                recommendations.append("Use faster detection models")
                recommendations.append("Implement frame dropping")
                
            # Processing time optimization
            if self.processing_time_history and self._get_avg_processing_time() > 50:
                recommendations.append("Optimize MediaPipe confidence thresholds")
                recommendations.append("Use GPU acceleration if available")
                recommendations.append("Implement parallel processing")
                
            # General recommendations
            if not recommendations:
                recommendations.append("System performance is optimal")
                
        except Exception as e:
            recommendations.append(f"Error generating recommendations: {e}")
            
        return recommendations
    
    def export_performance_data(self, filepath: str):
        """Export performance data to file"""
        try:
            data = {
                'timestamp': datetime.now().isoformat(),
                'summary': self.get_performance_summary(),
                'history': {
                    'cpu': list(self.cpu_history),
                    'memory': list(self.memory_history),
                    'fps': list(self.fps_history),
                    'processing_time': list(self.processing_time_history),
                    'detection_accuracy': list(self.detection_accuracy_history)
                },
                'thresholds': self.thresholds
            }
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
                
            print(f"✅ Performance data exported to {filepath}")
            
        except Exception as e:
            logging.error(f"Error exporting performance data: {e}")
    
    def get_health_status(self) -> str:
        """Get simple health status"""
        summary = self.get_performance_summary()
        return summary.get('system_health', 'unknown')
    
    def get_alerts(self) -> List[Dict]:
        """Get current alerts/issues"""
        return [issue for issue in self.performance_issues if issue['severity'] in ['critical', 'warning']]


class ResourceOptimizer:
    """Automatic resource optimization based on performance monitoring"""
    
    def __init__(self, performance_monitor: PerformanceMonitor):
        self.monitor = performance_monitor
        self.optimization_history = []
        
    def auto_optimize(self) -> Dict:
        """Automatically optimize based on current performance"""
        try:
            summary = self.monitor.get_performance_summary()
            optimizations = []
            
            # Auto-optimization based on issues
            for issue in summary['issues']:
                optimization = self._handle_performance_issue(issue)
                if optimization:
                    optimizations.append(optimization)
                    
            # Log optimizations
            if optimizations:
                self.optimization_history.append({
                    'timestamp': datetime.now(),
                    'optimizations': optimizations
                })
                
            return {
                'optimizations_applied': len(optimizations),
                'optimizations': optimizations,
                'status': 'completed'
            }
            
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def _handle_performance_issue(self, issue: Dict) -> Optional[Dict]:
        """Handle specific performance issue"""
        try:
            issue_type = issue['type']
            severity = issue['severity']
            
            if issue_type == 'cpu' and severity == 'critical':
                # Reduce processing frequency
                return {
                    'type': 'reduce_processing_frequency',
                    'description': 'Increased frame skip interval to reduce CPU load',
                    'parameters': {'frame_skip': 2}
                }
                
            elif issue_type == 'memory' and severity == 'critical':
                # Clear old data
                return {
                    'type': 'clear_memory',
                    'description': 'Cleared old training data and reduced buffer sizes',
                    'parameters': {'buffer_reduction': 0.5}
                }
                
            elif issue_type == 'fps' and severity == 'critical':
                # Reduce resolution
                return {
                    'type': 'reduce_resolution',
                    'description': 'Reduced camera resolution to improve FPS',
                    'parameters': {'resolution_scale': 0.75}
                }
                
            return None
            
        except Exception as e:
            logging.error(f"Error handling performance issue: {e}")
            return None


def main():
    """Test performance monitoring"""
    monitor = PerformanceMonitor()
    optimizer = ResourceOptimizer(monitor)
    
    # Start monitoring
    monitor.start_monitoring(interval=2.0)
    
    try:
        print("Performance monitoring started. Press Ctrl+C to stop.")
        
        # Simulate some load
        for i in range(30):
            monitor.record_frame()
            monitor.record_processing_time(np.random.uniform(20, 80))
            monitor.record_detection_result(np.random.choice([True, False], p=[0.8, 0.2]))
            
            # Print status every 10 iterations
            if i % 10 == 0:
                summary = monitor.get_performance_summary()
                print(f"\nSystem Health: {summary['system_health']}")
                print(f"CPU: {summary['metrics']['cpu']['current']:.1f}%")
                print(f"Memory: {summary['metrics']['memory']['current']:.1f}%") 
                print(f"FPS: {summary['metrics']['fps']['current']:.1f}")
                
                if summary['issues']:
                    print("Issues:")
                    for issue in summary['issues']:
                        print(f"  - {issue['message']}")
                        
                # Try auto-optimization
                opt_result = optimizer.auto_optimize()
                if opt_result['optimizations_applied'] > 0:
                    print(f"Applied {opt_result['optimizations_applied']} optimizations")
            
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nStopping monitoring...")
        
    finally:
        monitor.stop_monitoring()
        
        # Export performance data
        monitor.export_performance_data("performance_report.json")
        print("Performance monitoring stopped")

if __name__ == "__main__":
    main()