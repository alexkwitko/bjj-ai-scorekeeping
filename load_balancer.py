#!/usr/bin/env python3
"""
Load Balancing System for Concurrent Users
Handles request routing, connection management, and resource optimization
"""

import time
import threading
import queue
import random
from typing import Dict, List, Optional, Callable, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict, deque
from enum import Enum
import asyncio
import logging
import psutil
import weakref

class LoadBalancingStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_CONNECTIONS = "least_connections"
    WEIGHTED_ROUND_ROBIN = "weighted_round_robin"
    RESOURCE_BASED = "resource_based"
    RESPONSE_TIME_BASED = "response_time_based"

@dataclass
class ServerInstance:
    id: str
    weight: int = 1
    active_connections: int = 0
    total_requests: int = 0
    avg_response_time: float = 0.0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    last_health_check: float = 0.0
    is_healthy: bool = True
    max_connections: int = 100

@dataclass
class ConnectionInfo:
    session_id: str
    server_id: str
    start_time: float
    last_activity: float
    request_count: int = 0
    total_processing_time: float = 0.0

class ConnectionPool:
    """Manages connection pooling and lifecycle"""
    
    def __init__(self, max_connections: int = 1000):
        self.max_connections = max_connections
        self.active_connections = {}
        self.connection_queue = queue.Queue()
        self.lock = threading.RLock()
        
        # Connection statistics
        self.total_connections_created = 0
        self.total_connections_closed = 0
        self.peak_concurrent_connections = 0
    
    def create_connection(self, session_id: str, server_id: str) -> ConnectionInfo:
        """Create a new connection"""
        with self.lock:
            if len(self.active_connections) >= self.max_connections:
                # Remove oldest idle connection
                self._cleanup_idle_connections()
            
            connection = ConnectionInfo(
                session_id=session_id,
                server_id=server_id,
                start_time=time.time(),
                last_activity=time.time()
            )
            
            self.active_connections[session_id] = connection
            self.total_connections_created += 1
            
            # Update peak
            current_count = len(self.active_connections)
            if current_count > self.peak_concurrent_connections:
                self.peak_concurrent_connections = current_count
            
            return connection
    
    def get_connection(self, session_id: str) -> Optional[ConnectionInfo]:
        """Get existing connection"""
        with self.lock:
            return self.active_connections.get(session_id)
    
    def update_activity(self, session_id: str, processing_time: float = 0.0):
        """Update connection activity"""
        with self.lock:
            if session_id in self.active_connections:
                conn = self.active_connections[session_id]
                conn.last_activity = time.time()
                conn.request_count += 1
                if processing_time > 0:
                    conn.total_processing_time += processing_time
    
    def close_connection(self, session_id: str):
        """Close a connection"""
        with self.lock:
            if session_id in self.active_connections:
                del self.active_connections[session_id]
                self.total_connections_closed += 1
    
    def _cleanup_idle_connections(self):
        """Remove idle connections"""
        current_time = time.time()
        idle_threshold = 300  # 5 minutes
        
        idle_sessions = []
        for session_id, conn in self.active_connections.items():
            if current_time - conn.last_activity > idle_threshold:
                idle_sessions.append(session_id)
        
        for session_id in idle_sessions:
            del self.active_connections[session_id]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get connection pool statistics"""
        with self.lock:
            return {
                'active_connections': len(self.active_connections),
                'max_connections': self.max_connections,
                'total_created': self.total_connections_created,
                'total_closed': self.total_connections_closed,
                'peak_concurrent': self.peak_concurrent_connections,
                'utilization': len(self.active_connections) / self.max_connections
            }

class LoadBalancer:
    """Advanced load balancer with multiple strategies"""
    
    def __init__(self, strategy: LoadBalancingStrategy = LoadBalancingStrategy.RESOURCE_BASED):
        self.strategy = strategy
        self.servers = {}
        self.connection_pool = ConnectionPool()
        
        # Round robin state
        self.round_robin_index = 0
        
        # Request routing history
        self.request_history = deque(maxlen=10000)
        self.response_times = defaultdict(list)
        
        # Health monitoring
        self.health_check_interval = 30  # seconds
        self.health_check_thread = None
        self.running = False
        
        # Statistics
        self.total_requests = 0
        self.failed_requests = 0
        self.avg_response_time = 0.0
        
        self.lock = threading.RLock()
        self.logger = logging.getLogger(__name__)
    
    def add_server(self, server_id: str, weight: int = 1, max_connections: int = 100):
        """Add a server instance"""
        with self.lock:
            self.servers[server_id] = ServerInstance(
                id=server_id,
                weight=weight,
                max_connections=max_connections
            )
            self.logger.info(f"Added server {server_id} with weight {weight}")
    
    def remove_server(self, server_id: str):
        """Remove a server instance"""
        with self.lock:
            if server_id in self.servers:
                del self.servers[server_id]
                self.logger.info(f"Removed server {server_id}")
    
    def get_server_for_request(self, session_id: str = None) -> Optional[str]:
        """Get the best server for a request"""
        with self.lock:
            healthy_servers = [s for s in self.servers.values() if s.is_healthy]
            
            if not healthy_servers:
                return None
            
            if self.strategy == LoadBalancingStrategy.ROUND_ROBIN:
                return self._round_robin_selection(healthy_servers)
            elif self.strategy == LoadBalancingStrategy.LEAST_CONNECTIONS:
                return self._least_connections_selection(healthy_servers)
            elif self.strategy == LoadBalancingStrategy.WEIGHTED_ROUND_ROBIN:
                return self._weighted_round_robin_selection(healthy_servers)
            elif self.strategy == LoadBalancingStrategy.RESOURCE_BASED:
                return self._resource_based_selection(healthy_servers)
            elif self.strategy == LoadBalancingStrategy.RESPONSE_TIME_BASED:
                return self._response_time_based_selection(healthy_servers)
            else:
                return healthy_servers[0].id
    
    def _round_robin_selection(self, servers: List[ServerInstance]) -> str:
        """Round robin server selection"""
        server = servers[self.round_robin_index % len(servers)]
        self.round_robin_index += 1
        return server.id
    
    def _least_connections_selection(self, servers: List[ServerInstance]) -> str:
        """Select server with least connections"""
        return min(servers, key=lambda s: s.active_connections).id
    
    def _weighted_round_robin_selection(self, servers: List[ServerInstance]) -> str:
        """Weighted round robin selection"""
        weights = [s.weight for s in servers]
        total_weight = sum(weights)
        
        if total_weight == 0:
            return servers[0].id
        
        r = random.uniform(0, total_weight)
        cumulative_weight = 0
        
        for server in servers:
            cumulative_weight += server.weight
            if r <= cumulative_weight:
                return server.id
        
        return servers[-1].id
    
    def _resource_based_selection(self, servers: List[ServerInstance]) -> str:
        """Select server based on resource utilization"""
        def resource_score(server):
            # Lower score is better
            cpu_score = server.cpu_usage / 100.0
            memory_score = server.memory_usage / 100.0
            connection_score = server.active_connections / server.max_connections
            
            # Weighted combination
            return (cpu_score * 0.4 + memory_score * 0.3 + connection_score * 0.3)
        
        return min(servers, key=resource_score).id
    
    def _response_time_based_selection(self, servers: List[ServerInstance]) -> str:
        """Select server based on average response time"""
        return min(servers, key=lambda s: s.avg_response_time or float('inf')).id
    
    def handle_request(self, session_id: str, request_handler: Callable) -> Any:
        """Handle a request with load balancing"""
        start_time = time.time()
        
        try:
            # Get or create connection
            connection = self.connection_pool.get_connection(session_id)
            if not connection:
                server_id = self.get_server_for_request(session_id)
                if not server_id:
                    raise Exception("No healthy servers available")
                
                connection = self.connection_pool.create_connection(session_id, server_id)
            
            server = self.servers[connection.server_id]
            
            # Update server stats
            with self.lock:
                server.active_connections += 1
                server.total_requests += 1
            
            try:
                # Execute request
                result = request_handler()
                
                # Record successful request
                processing_time = time.time() - start_time
                self._record_successful_request(connection.server_id, processing_time)
                self.connection_pool.update_activity(session_id, processing_time)
                
                return result
                
            finally:
                with self.lock:
                    server.active_connections -= 1
        
        except Exception as e:
            self.failed_requests += 1
            self.logger.error(f"Request failed: {e}")
            raise
        
        finally:
            self.total_requests += 1
    
    def _record_successful_request(self, server_id: str, processing_time: float):
        """Record successful request metrics"""
        with self.lock:
            server = self.servers[server_id]
            
            # Update response time history
            self.response_times[server_id].append(processing_time)
            if len(self.response_times[server_id]) > 100:
                self.response_times[server_id].pop(0)
            
            # Calculate new average
            response_times = self.response_times[server_id]
            server.avg_response_time = sum(response_times) / len(response_times)
            
            # Update global average
            all_times = []
            for times in self.response_times.values():
                all_times.extend(times)
            
            if all_times:
                self.avg_response_time = sum(all_times) / len(all_times)
    
    def start_health_monitoring(self):
        """Start health monitoring thread"""
        if self.health_check_thread is None:
            self.running = True
            self.health_check_thread = threading.Thread(target=self._health_check_loop, daemon=True)
            self.health_check_thread.start()
    
    def stop_health_monitoring(self):
        """Stop health monitoring"""
        self.running = False
        if self.health_check_thread:
            self.health_check_thread.join(timeout=5)
    
    def _health_check_loop(self):
        """Health check monitoring loop"""
        while self.running:
            try:
                self._perform_health_checks()
                time.sleep(self.health_check_interval)
            except Exception as e:
                self.logger.error(f"Error in health check: {e}")
    
    def _perform_health_checks(self):
        """Perform health checks on all servers"""
        current_time = time.time()
        
        with self.lock:
            for server in self.servers.values():
                try:
                    # Update resource usage (simplified for single instance)
                    server.cpu_usage = psutil.cpu_percent()
                    server.memory_usage = psutil.virtual_memory().percent
                    server.last_health_check = current_time
                    
                    # Health determination logic
                    server.is_healthy = (
                        server.cpu_usage < 90 and
                        server.memory_usage < 90 and
                        server.active_connections < server.max_connections
                    )
                    
                except Exception as e:
                    self.logger.warning(f"Health check failed for server {server.id}: {e}")
                    server.is_healthy = False
    
    def get_load_balancer_stats(self) -> Dict[str, Any]:
        """Get comprehensive load balancer statistics"""
        with self.lock:
            server_stats = {}
            for server_id, server in self.servers.items():
                server_stats[server_id] = {
                    'active_connections': server.active_connections,
                    'total_requests': server.total_requests,
                    'avg_response_time': server.avg_response_time,
                    'cpu_usage': server.cpu_usage,
                    'memory_usage': server.memory_usage,
                    'is_healthy': server.is_healthy,
                    'weight': server.weight,
                    'max_connections': server.max_connections
                }
            
            return {
                'strategy': self.strategy.value,
                'total_servers': len(self.servers),
                'healthy_servers': sum(1 for s in self.servers.values() if s.is_healthy),
                'total_requests': self.total_requests,
                'failed_requests': self.failed_requests,
                'success_rate': ((self.total_requests - self.failed_requests) / self.total_requests * 100) if self.total_requests > 0 else 0,
                'avg_response_time': self.avg_response_time,
                'connection_pool': self.connection_pool.get_stats(),
                'servers': server_stats
            }
    
    def set_strategy(self, strategy: LoadBalancingStrategy):
        """Change load balancing strategy"""
        with self.lock:
            self.strategy = strategy
            self.logger.info(f"Load balancing strategy changed to {strategy.value}")

class ConcurrencyManager:
    """Manages concurrent user sessions and resource allocation"""
    
    def __init__(self, max_concurrent_users: int = 500):
        self.max_concurrent_users = max_concurrent_users
        self.active_sessions = {}
        self.session_locks = defaultdict(threading.RLock)
        self.global_lock = threading.RLock()
        
        # Rate limiting
        self.rate_limits = defaultdict(lambda: {'requests': 0, 'window_start': time.time()})
        self.max_requests_per_minute = 60
        
        # Resource allocation
        self.cpu_allocation = {}
        self.memory_allocation = {}
    
    def create_session(self, session_id: str, user_priority: int = 1) -> bool:
        """Create a new user session"""
        with self.global_lock:
            if len(self.active_sessions) >= self.max_concurrent_users:
                return False
            
            self.active_sessions[session_id] = {
                'start_time': time.time(),
                'last_activity': time.time(),
                'priority': user_priority,
                'request_count': 0,
                'allocated_cpu': 0.0,
                'allocated_memory': 0.0
            }
            
            return True
    
    def check_rate_limit(self, session_id: str) -> bool:
        """Check if session is within rate limits"""
        current_time = time.time()
        rate_info = self.rate_limits[session_id]
        
        # Reset window if needed
        if current_time - rate_info['window_start'] >= 60:
            rate_info['requests'] = 0
            rate_info['window_start'] = current_time
        
        # Check limit
        if rate_info['requests'] >= self.max_requests_per_minute:
            return False
        
        rate_info['requests'] += 1
        return True
    
    def update_session_activity(self, session_id: str):
        """Update session activity timestamp"""
        with self.global_lock:
            if session_id in self.active_sessions:
                self.active_sessions[session_id]['last_activity'] = time.time()
                self.active_sessions[session_id]['request_count'] += 1
    
    def cleanup_inactive_sessions(self, timeout_minutes: int = 30):
        """Remove inactive sessions"""
        current_time = time.time()
        timeout_seconds = timeout_minutes * 60
        
        with self.global_lock:
            inactive_sessions = []
            for session_id, info in self.active_sessions.items():
                if current_time - info['last_activity'] > timeout_seconds:
                    inactive_sessions.append(session_id)
            
            for session_id in inactive_sessions:
                del self.active_sessions[session_id]
                if session_id in self.rate_limits:
                    del self.rate_limits[session_id]
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get session management statistics"""
        with self.global_lock:
            return {
                'active_sessions': len(self.active_sessions),
                'max_concurrent_users': self.max_concurrent_users,
                'utilization': len(self.active_sessions) / self.max_concurrent_users,
                'total_requests': sum(info['request_count'] for info in self.active_sessions.values())
            }

# Global instances
load_balancer = LoadBalancer()
concurrency_manager = ConcurrencyManager()

def initialize_load_balancing(
    strategy: LoadBalancingStrategy = LoadBalancingStrategy.RESOURCE_BASED,
    max_concurrent_users: int = 500,
    server_configs: List[Dict[str, Any]] = None
) -> Tuple[LoadBalancer, ConcurrencyManager]:
    """Initialize load balancing system"""
    global load_balancer, concurrency_manager
    
    # Initialize load balancer
    load_balancer = LoadBalancer(strategy)
    
    # Add servers (default to single instance)
    if server_configs:
        for config in server_configs:
            load_balancer.add_server(**config)
    else:
        load_balancer.add_server("main", weight=1, max_connections=200)
    
    # Start health monitoring
    load_balancer.start_health_monitoring()
    
    # Initialize concurrency manager
    concurrency_manager = ConcurrencyManager(max_concurrent_users)
    
    return load_balancer, concurrency_manager

def load_balanced_request(session_id: str):
    """Decorator for load-balanced request handling"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            # Check session and rate limits
            if not concurrency_manager.check_rate_limit(session_id):
                raise Exception("Rate limit exceeded")
            
            # Create session if needed
            if session_id not in concurrency_manager.active_sessions:
                if not concurrency_manager.create_session(session_id):
                    raise Exception("Maximum concurrent users reached")
            
            # Handle request with load balancing
            def request_handler():
                concurrency_manager.update_session_activity(session_id)
                return func(*args, **kwargs)
            
            return load_balancer.handle_request(session_id, request_handler)
        
        return wrapper
    return decorator