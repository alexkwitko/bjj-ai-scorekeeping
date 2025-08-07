"""
Health Monitoring Dashboard
Real-time system health and performance monitoring
"""

import psutil
import time
import json
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import logging
from pathlib import Path
import sqlite3
import requests
from collections import deque

@dataclass
class SystemMetrics:
    """System performance metrics"""
    timestamp: str
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    memory_available_mb: float
    disk_percent: float
    disk_used_gb: float
    disk_free_gb: float
    gpu_percent: Optional[float] = None
    gpu_memory_mb: Optional[float] = None
    temperature_celsius: Optional[float] = None

@dataclass  
class ServiceStatus:
    """Individual service health status"""
    name: str
    status: str  # 'healthy', 'degraded', 'critical', 'offline'
    last_check: str
    response_time_ms: Optional[float] = None
    error_message: Optional[str] = None
    uptime_seconds: Optional[float] = None
    version: Optional[str] = None

@dataclass
class ApplicationMetrics:
    """Application-specific metrics"""
    timestamp: str
    total_detections: int
    successful_detections: int
    failed_detections: int
    average_detection_time_ms: float
    active_websocket_connections: int
    database_connections: int
    model_accuracy: Optional[float] = None
    model_version: Optional[str] = None

class HealthMonitoringSystem:
    """
    Comprehensive health monitoring for the BJJ scoring system
    Tracks system resources, service health, and application performance
    """
    
    def __init__(self, db_path: str = "health_monitoring.db"):
        self.db_path = Path(db_path)
        self.logger = logging.getLogger(__name__)
        
        # Monitoring configuration
        self.monitoring_interval = 30  # seconds
        self.alert_thresholds = {
            'cpu_percent': 80.0,
            'memory_percent': 85.0,
            'disk_percent': 90.0,
            'response_time_ms': 5000.0,
            'detection_failure_rate': 0.2  # 20%
        }
        
        # In-memory data for dashboard
        self.recent_system_metrics = deque(maxlen=720)  # 6 hours at 30s intervals
        self.recent_app_metrics = deque(maxlen=720)
        self.service_statuses = {}
        
        # Services to monitor
        self.monitored_services = [
            {'name': 'web_server', 'url': 'http://localhost:5000/health', 'type': 'http'},
            {'name': 'websocket', 'url': 'ws://localhost:5000/ws', 'type': 'websocket'},
            {'name': 'database', 'type': 'database'},
            {'name': 'mediapipe', 'type': 'ml_service'},
            {'name': 'gesture_detection', 'type': 'ml_service'}
        ]
        
        # Initialize database
        self._init_database()
        
        # Start monitoring thread
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        
        # Alert tracking
        self.active_alerts = {}
        self.alert_history = []
    
    def _init_database(self):
        """Initialize health monitoring database"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # System metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cpu_percent REAL,
                memory_percent REAL,
                memory_used_mb REAL,
                memory_available_mb REAL,
                disk_percent REAL,
                disk_used_gb REAL,
                disk_free_gb REAL,
                gpu_percent REAL,
                gpu_memory_mb REAL,
                temperature_celsius REAL
            )
        ''')
        
        # Service status table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS service_status (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                service_name TEXT NOT NULL,
                status TEXT NOT NULL,
                response_time_ms REAL,
                error_message TEXT,
                uptime_seconds REAL,
                version TEXT
            )
        ''')
        
        # Application metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS app_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                total_detections INTEGER,
                successful_detections INTEGER,
                failed_detections INTEGER,
                average_detection_time_ms REAL,
                active_websocket_connections INTEGER,
                database_connections INTEGER,
                model_accuracy REAL,
                model_version TEXT
            )
        ''')
        
        # Alerts table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                resolved BOOLEAN DEFAULT FALSE,
                resolved_at TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def get_current_health_status(self) -> Dict:
        """Get current overall health status"""
        
        try:
            # Get latest metrics
            system_metrics = self._collect_system_metrics()
            app_metrics = self._collect_app_metrics()
            
            # Update service statuses
            for service in self.monitored_services:
                self._check_service_health(service)
            
            # Calculate overall health score
            health_score = self._calculate_health_score()
            
            # Determine overall status
            if health_score >= 90:
                overall_status = "healthy"
                status_color = "green"
            elif health_score >= 70:
                overall_status = "degraded"
                status_color = "yellow"
            else:
                overall_status = "critical"
                status_color = "red"
            
            return {
                'overall_status': overall_status,
                'status_color': status_color,
                'health_score': health_score,
                'last_updated': datetime.now().isoformat(),
                'system_metrics': asdict(system_metrics),
                'app_metrics': asdict(app_metrics) if app_metrics else None,
                'service_statuses': {name: asdict(status) for name, status in self.service_statuses.items()},
                'active_alerts': list(self.active_alerts.values()),
                'uptime_seconds': self._get_system_uptime()
            }
            
        except Exception as e:
            self.logger.error(f"Error getting health status: {e}")
            return {
                'overall_status': 'critical',
                'status_color': 'red',
                'health_score': 0,
                'error': str(e)
            }
    
    def get_historical_metrics(self, hours: int = 6) -> Dict:
        """Get historical metrics for dashboard charts"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Calculate time range
            end_time = datetime.now()
            start_time = end_time - timedelta(hours=hours)
            
            # Get system metrics
            cursor.execute('''
                SELECT timestamp, cpu_percent, memory_percent, disk_percent
                FROM system_metrics
                WHERE timestamp >= ?
                ORDER BY timestamp
            ''', (start_time.isoformat(),))
            
            system_data = []
            for row in cursor.fetchall():
                system_data.append({
                    'timestamp': row[0],
                    'cpu_percent': row[1],
                    'memory_percent': row[2],
                    'disk_percent': row[3]
                })
            
            # Get application metrics
            cursor.execute('''
                SELECT timestamp, total_detections, successful_detections, 
                       failed_detections, average_detection_time_ms
                FROM app_metrics
                WHERE timestamp >= ?
                ORDER BY timestamp
            ''', (start_time.isoformat(),))
            
            app_data = []
            for row in cursor.fetchall():
                success_rate = (row[2] / max(row[1], 1)) * 100 if row[1] > 0 else 0
                app_data.append({
                    'timestamp': row[0],
                    'total_detections': row[1],
                    'success_rate': success_rate,
                    'detection_time_ms': row[4]
                })
            
            conn.close()
            
            return {
                'system_metrics': system_data,
                'app_metrics': app_data,
                'time_range': {
                    'start': start_time.isoformat(),
                    'end': end_time.isoformat(),
                    'hours': hours
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error getting historical metrics: {e}")
            return {'error': str(e)}
    
    def get_service_details(self, service_name: str) -> Dict:
        """Get detailed information about a specific service"""
        
        if service_name not in self.service_statuses:
            return {'error': 'Service not found'}
        
        try:
            status = self.service_statuses[service_name]
            
            # Get recent status history
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT timestamp, status, response_time_ms, error_message
                FROM service_status
                WHERE service_name = ?
                ORDER BY timestamp DESC
                LIMIT 100
            ''', (service_name,))
            
            history = []
            for row in cursor.fetchall():
                history.append({
                    'timestamp': row[0],
                    'status': row[1],
                    'response_time_ms': row[2],
                    'error_message': row[3]
                })
            
            conn.close()
            
            # Calculate uptime percentage (last 24 hours)
            uptime_percentage = self._calculate_service_uptime(service_name, hours=24)
            
            return {
                'current_status': asdict(status),
                'uptime_percentage_24h': uptime_percentage,
                'history': history,
                'service_specific_metrics': self._get_service_metrics(service_name)
            }
            
        except Exception as e:
            self.logger.error(f"Error getting service details for {service_name}: {e}")
            return {'error': str(e)}
    
    def trigger_health_check(self) -> Dict:
        """Manually trigger a comprehensive health check"""
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'system_check': self._deep_system_check(),
            'service_checks': {},
            'performance_test': self._run_performance_test(),
            'recommendations': []
        }
        
        # Check all services
        for service in self.monitored_services:
            results['service_checks'][service['name']] = self._comprehensive_service_check(service)
        
        # Generate recommendations
        results['recommendations'] = self._generate_health_recommendations(results)
        
        return results
    
    def _monitoring_loop(self):
        """Main monitoring loop running in background thread"""
        
        while self.monitoring_active:
            try:
                # Collect metrics
                system_metrics = self._collect_system_metrics()
                app_metrics = self._collect_app_metrics()
                
                # Store in memory for dashboard
                self.recent_system_metrics.append(system_metrics)
                if app_metrics:
                    self.recent_app_metrics.append(app_metrics)
                
                # Store in database
                self._store_system_metrics(system_metrics)
                if app_metrics:
                    self._store_app_metrics(app_metrics)
                
                # Check services
                for service in self.monitored_services:
                    status = self._check_service_health(service)
                    self._store_service_status(status)
                
                # Check for alerts
                self._check_alert_conditions()
                
                # Cleanup old data
                if len(self.recent_system_metrics) % 120 == 0:  # Every hour
                    self._cleanup_old_data()
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
            
            time.sleep(self.monitoring_interval)
    
    def _collect_system_metrics(self) -> SystemMetrics:
        """Collect current system performance metrics"""
        
        # CPU and Memory
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        # Disk usage
        disk = psutil.disk_usage('/')
        
        # GPU metrics (if available)
        gpu_percent = None
        gpu_memory_mb = None
        try:
            # Try to get GPU info (would need additional dependencies)
            pass
        except:
            pass
        
        # Temperature (if available)
        temperature = None
        try:
            if hasattr(psutil, 'sensors_temperatures'):
                temps = psutil.sensors_temperatures()
                if temps:
                    # Get average temperature
                    all_temps = []
                    for sensor_temps in temps.values():
                        for temp in sensor_temps:
                            if temp.current:
                                all_temps.append(temp.current)
                    if all_temps:
                        temperature = sum(all_temps) / len(all_temps)
        except:
            pass
        
        return SystemMetrics(
            timestamp=datetime.now().isoformat(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            memory_used_mb=memory.used / (1024 * 1024),
            memory_available_mb=memory.available / (1024 * 1024),
            disk_percent=disk.percent,
            disk_used_gb=disk.used / (1024 * 1024 * 1024),
            disk_free_gb=disk.free / (1024 * 1024 * 1024),
            gpu_percent=gpu_percent,
            gpu_memory_mb=gpu_memory_mb,
            temperature_celsius=temperature
        )
    
    def _collect_app_metrics(self) -> Optional[ApplicationMetrics]:
        """Collect application-specific metrics"""
        
        try:
            # These would be collected from the actual application
            # For now, return placeholder metrics
            
            return ApplicationMetrics(
                timestamp=datetime.now().isoformat(),
                total_detections=0,
                successful_detections=0,
                failed_detections=0,
                average_detection_time_ms=0.0,
                active_websocket_connections=0,
                database_connections=1,
                model_accuracy=None,
                model_version=None
            )
            
        except Exception as e:
            self.logger.error(f"Error collecting app metrics: {e}")
            return None
    
    def _check_service_health(self, service_config: Dict) -> ServiceStatus:
        """Check health of an individual service"""
        
        service_name = service_config['name']
        service_type = service_config['type']
        
        start_time = time.time()
        
        try:
            if service_type == 'http':
                response = requests.get(
                    service_config['url'], 
                    timeout=5,
                    headers={'User-Agent': 'HealthMonitor/1.0'}
                )
                
                response_time = (time.time() - start_time) * 1000
                
                if response.status_code == 200:
                    status = ServiceStatus(
                        name=service_name,
                        status='healthy',
                        last_check=datetime.now().isoformat(),
                        response_time_ms=response_time,
                        version=response.headers.get('X-App-Version')
                    )
                else:
                    status = ServiceStatus(
                        name=service_name,
                        status='degraded',
                        last_check=datetime.now().isoformat(),
                        response_time_ms=response_time,
                        error_message=f"HTTP {response.status_code}"
                    )
                    
            elif service_type == 'database':
                # Test database connection
                from database_sqlite import db
                if db.test_connection():
                    response_time = (time.time() - start_time) * 1000
                    status = ServiceStatus(
                        name=service_name,
                        status='healthy',
                        last_check=datetime.now().isoformat(),
                        response_time_ms=response_time
                    )
                else:
                    status = ServiceStatus(
                        name=service_name,
                        status='critical',
                        last_check=datetime.now().isoformat(),
                        error_message="Database connection failed"
                    )
                    
            elif service_type == 'ml_service':
                # Test ML service availability
                try:
                    from pose_utils import count_fingers
                    # This would be a more comprehensive test
                    status = ServiceStatus(
                        name=service_name,
                        status='healthy',
                        last_check=datetime.now().isoformat(),
                        response_time_ms=(time.time() - start_time) * 1000
                    )
                except Exception as e:
                    status = ServiceStatus(
                        name=service_name,
                        status='critical',
                        last_check=datetime.now().isoformat(),
                        error_message=str(e)
                    )
                    
            else:
                status = ServiceStatus(
                    name=service_name,
                    status='offline',
                    last_check=datetime.now().isoformat(),
                    error_message="Unknown service type"
                )
                
        except Exception as e:
            status = ServiceStatus(
                name=service_name,
                status='offline',
                last_check=datetime.now().isoformat(),
                error_message=str(e)
            )
        
        self.service_statuses[service_name] = status
        return status
    
    def _calculate_health_score(self) -> float:
        """Calculate overall health score (0-100)"""
        
        score = 100.0
        
        # System metrics contribution (40%)
        if self.recent_system_metrics:
            latest_system = self.recent_system_metrics[-1]
            
            # CPU penalty
            if latest_system.cpu_percent > self.alert_thresholds['cpu_percent']:
                score -= 15
            elif latest_system.cpu_percent > 60:
                score -= 5
            
            # Memory penalty
            if latest_system.memory_percent > self.alert_thresholds['memory_percent']:
                score -= 15
            elif latest_system.memory_percent > 70:
                score -= 5
            
            # Disk penalty
            if latest_system.disk_percent > self.alert_thresholds['disk_percent']:
                score -= 10
            elif latest_system.disk_percent > 80:
                score -= 3
        
        # Service health contribution (40%)
        total_services = len(self.service_statuses)
        if total_services > 0:
            healthy_services = sum(1 for s in self.service_statuses.values() if s.status == 'healthy')
            degraded_services = sum(1 for s in self.service_statuses.values() if s.status == 'degraded')
            
            service_score = (healthy_services + 0.5 * degraded_services) / total_services
            score = score * 0.6 + (service_score * 40)
        
        # Active alerts penalty (20%)
        alert_penalty = min(len(self.active_alerts) * 5, 20)
        score -= alert_penalty
        
        return max(0, min(100, score))
    
    def _check_alert_conditions(self):
        """Check if any alert conditions are met"""
        
        if not self.recent_system_metrics:
            return
        
        latest_metrics = self.recent_system_metrics[-1]
        
        # CPU alert
        if latest_metrics.cpu_percent > self.alert_thresholds['cpu_percent']:
            self._trigger_alert('high_cpu', 'warning', 
                              f"CPU usage at {latest_metrics.cpu_percent:.1f}%")
        else:
            self._clear_alert('high_cpu')
        
        # Memory alert
        if latest_metrics.memory_percent > self.alert_thresholds['memory_percent']:
            self._trigger_alert('high_memory', 'warning',
                              f"Memory usage at {latest_metrics.memory_percent:.1f}%")
        else:
            self._clear_alert('high_memory')
        
        # Disk alert
        if latest_metrics.disk_percent > self.alert_thresholds['disk_percent']:
            self._trigger_alert('high_disk', 'critical',
                              f"Disk usage at {latest_metrics.disk_percent:.1f}%")
        else:
            self._clear_alert('high_disk')
        
        # Service alerts
        for service_name, status in self.service_statuses.items():
            if status.status == 'critical' or status.status == 'offline':
                self._trigger_alert(f'service_{service_name}', 'critical',
                                  f"Service {service_name} is {status.status}")
            else:
                self._clear_alert(f'service_{service_name}')
    
    def _trigger_alert(self, alert_type: str, severity: str, message: str):
        """Trigger an alert"""
        
        if alert_type not in self.active_alerts:
            alert = {
                'type': alert_type,
                'severity': severity,
                'message': message,
                'triggered_at': datetime.now().isoformat(),
                'count': 1
            }
            
            self.active_alerts[alert_type] = alert
            self.logger.warning(f"Alert triggered: {message}")
            
            # Store in database
            self._store_alert(alert)
            
        else:
            # Update existing alert
            self.active_alerts[alert_type]['count'] += 1
            self.active_alerts[alert_type]['message'] = message
    
    def _clear_alert(self, alert_type: str):
        """Clear an alert"""
        
        if alert_type in self.active_alerts:
            self.logger.info(f"Alert cleared: {alert_type}")
            del self.active_alerts[alert_type]
    
    def _store_system_metrics(self, metrics: SystemMetrics):
        """Store system metrics in database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO system_metrics 
                (timestamp, cpu_percent, memory_percent, memory_used_mb, memory_available_mb,
                 disk_percent, disk_used_gb, disk_free_gb, gpu_percent, gpu_memory_mb, temperature_celsius)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                metrics.timestamp, metrics.cpu_percent, metrics.memory_percent,
                metrics.memory_used_mb, metrics.memory_available_mb,
                metrics.disk_percent, metrics.disk_used_gb, metrics.disk_free_gb,
                metrics.gpu_percent, metrics.gpu_memory_mb, metrics.temperature_celsius
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error storing system metrics: {e}")
    
    def _store_service_status(self, status: ServiceStatus):
        """Store service status in database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO service_status
                (timestamp, service_name, status, response_time_ms, error_message, uptime_seconds, version)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                status.last_check, status.name, status.status,
                status.response_time_ms, status.error_message,
                status.uptime_seconds, status.version
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error storing service status: {e}")
    
    def _store_app_metrics(self, metrics: ApplicationMetrics):
        """Store application metrics in database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO app_metrics
                (timestamp, total_detections, successful_detections, failed_detections,
                 average_detection_time_ms, active_websocket_connections, database_connections,
                 model_accuracy, model_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                metrics.timestamp, metrics.total_detections, metrics.successful_detections,
                metrics.failed_detections, metrics.average_detection_time_ms,
                metrics.active_websocket_connections, metrics.database_connections,
                metrics.model_accuracy, metrics.model_version
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error storing app metrics: {e}")
    
    def _store_alert(self, alert: Dict):
        """Store alert in database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO alerts (timestamp, alert_type, severity, message)
                VALUES (?, ?, ?, ?)
            ''', (
                alert['triggered_at'], alert['type'], 
                alert['severity'], alert['message']
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error storing alert: {e}")
    
    def _cleanup_old_data(self):
        """Clean up old monitoring data"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Keep only last 7 days of system metrics
            cutoff_date = (datetime.now() - timedelta(days=7)).isoformat()
            
            cursor.execute('DELETE FROM system_metrics WHERE timestamp < ?', (cutoff_date,))
            cursor.execute('DELETE FROM service_status WHERE timestamp < ?', (cutoff_date,))
            cursor.execute('DELETE FROM app_metrics WHERE timestamp < ?', (cutoff_date,))
            
            # Keep alerts for 30 days
            alert_cutoff = (datetime.now() - timedelta(days=30)).isoformat()
            cursor.execute('DELETE FROM alerts WHERE timestamp < ?', (alert_cutoff,))
            
            conn.commit()
            conn.close()
            
            self.logger.info("Cleaned up old monitoring data")
            
        except Exception as e:
            self.logger.error(f"Error cleaning up old data: {e}")
    
    def _get_system_uptime(self) -> float:
        """Get system uptime in seconds"""
        
        try:
            return time.time() - psutil.boot_time()
        except:
            return 0.0
    
    def _deep_system_check(self) -> Dict:
        """Perform deep system health check"""
        
        return {
            'status': 'completed',
            'cpu_cores': psutil.cpu_count(),
            'total_memory_gb': psutil.virtual_memory().total / (1024**3),
            'python_version': f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
            'available_disk_space_gb': psutil.disk_usage('/').free / (1024**3)
        }
    
    def _run_performance_test(self) -> Dict:
        """Run basic performance test"""
        
        # Simple CPU test
        start_time = time.time()
        sum(i * i for i in range(100000))
        cpu_test_time = time.time() - start_time
        
        return {
            'cpu_test_ms': cpu_test_time * 1000,
            'memory_available_mb': psutil.virtual_memory().available / (1024 * 1024)
        }
    
    def _comprehensive_service_check(self, service_config: Dict) -> Dict:
        """Comprehensive check for a service"""
        
        basic_check = self._check_service_health(service_config)
        
        return {
            'basic_status': asdict(basic_check),
            'detailed_metrics': self._get_service_metrics(service_config['name'])
        }
    
    def _get_service_metrics(self, service_name: str) -> Dict:
        """Get service-specific metrics"""
        
        # Placeholder for service-specific metrics
        return {
            'requests_per_minute': 0,
            'error_rate': 0.0,
            'cache_hit_rate': 0.0
        }
    
    def _calculate_service_uptime(self, service_name: str, hours: int) -> float:
        """Calculate service uptime percentage"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            start_time = (datetime.now() - timedelta(hours=hours)).isoformat()
            
            cursor.execute('''
                SELECT COUNT(*) as total,
                       COUNT(CASE WHEN status = 'healthy' THEN 1 END) as healthy
                FROM service_status
                WHERE service_name = ? AND timestamp >= ?
            ''', (service_name, start_time))
            
            row = cursor.fetchone()
            conn.close()
            
            if row and row[0] > 0:
                return (row[1] / row[0]) * 100
            else:
                return 0.0
                
        except Exception as e:
            self.logger.error(f"Error calculating uptime for {service_name}: {e}")
            return 0.0
    
    def _generate_health_recommendations(self, health_check_results: Dict) -> List[str]:
        """Generate health recommendations based on check results"""
        
        recommendations = []
        
        system_check = health_check_results.get('system_check', {})
        
        # Disk space recommendation
        if system_check.get('available_disk_space_gb', 0) < 5:
            recommendations.append("Warning: Low disk space. Consider cleaning up old data or expanding storage.")
        
        # Memory recommendation  
        if self.recent_system_metrics and self.recent_system_metrics[-1].memory_percent > 80:
            recommendations.append("High memory usage detected. Consider optimizing application memory usage.")
        
        # Service recommendations
        for service_name, service_status in self.service_statuses.items():
            if service_status.status != 'healthy':
                recommendations.append(f"Service '{service_name}' requires attention: {service_status.error_message or 'Status is ' + service_status.status}")
        
        if not recommendations:
            recommendations.append("All systems are operating normally.")
        
        return recommendations

# Global health monitoring system
health_monitor = HealthMonitoringSystem()