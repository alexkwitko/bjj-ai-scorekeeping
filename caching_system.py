#!/usr/bin/env python3
"""
Advanced Caching System for BJJ AI Scorekeeping
Implements multi-level caching with LRU, TTL, and intelligent invalidation
"""

import time
import threading
import hashlib
import pickle
import json
from typing import Any, Dict, Optional, Callable, Union, List
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import weakref
import logging

class CacheLevel(Enum):
    MEMORY = "memory"
    DISK = "disk"
    REDIS = "redis"
    DATABASE = "database"

@dataclass
class CacheEntry:
    value: Any
    created_at: float
    last_accessed: float
    access_count: int = 0
    ttl_seconds: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    size_bytes: int = 0

class LRUCache:
    """Thread-safe LRU cache with TTL support"""
    
    def __init__(self, max_size: int = 1000, default_ttl: Optional[float] = None):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.cache = OrderedDict()
        self.lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
    
    def get(self, key: str) -> Optional[Any]:
        with self.lock:
            if key not in self.cache:
                self.misses += 1
                return None
            
            entry = self.cache[key]
            
            # Check TTL
            if entry.ttl_seconds and (time.time() - entry.created_at) > entry.ttl_seconds:
                del self.cache[key]
                self.misses += 1
                return None
            
            # Update access stats
            entry.last_accessed = time.time()
            entry.access_count += 1
            
            # Move to end (most recently used)
            self.cache.move_to_end(key)
            
            self.hits += 1
            return entry.value
    
    def put(self, key: str, value: Any, ttl_seconds: Optional[float] = None, tags: List[str] = None):
        with self.lock:
            current_time = time.time()
            
            # Calculate size
            try:
                size_bytes = len(pickle.dumps(value))
            except:
                size_bytes = 0
            
            entry = CacheEntry(
                value=value,
                created_at=current_time,
                last_accessed=current_time,
                ttl_seconds=ttl_seconds or self.default_ttl,
                tags=tags or [],
                size_bytes=size_bytes
            )
            
            if key in self.cache:
                # Update existing entry
                self.cache[key] = entry
                self.cache.move_to_end(key)
            else:
                # Add new entry
                self.cache[key] = entry
                
                # Evict if necessary
                while len(self.cache) > self.max_size:
                    oldest_key = next(iter(self.cache))
                    del self.cache[oldest_key]
                    self.evictions += 1
    
    def delete(self, key: str) -> bool:
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                return True
            return False
    
    def clear(self):
        with self.lock:
            self.cache.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            total_requests = self.hits + self.misses
            hit_rate = (self.hits / total_requests * 100) if total_requests > 0 else 0
            
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'hits': self.hits,
                'misses': self.misses,
                'hit_rate': hit_rate,
                'evictions': self.evictions,
                'total_size_bytes': sum(entry.size_bytes for entry in self.cache.values())
            }

class SmartCache:
    """Intelligent multi-level caching system"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # Initialize cache levels
        self.memory_cache = LRUCache(
            max_size=self.config.get('memory_max_size', 1000),
            default_ttl=self.config.get('memory_default_ttl', 300)  # 5 minutes
        )
        
        # Cache dependencies tracking
        self.dependencies = {}
        self.tags_to_keys = {}
        
        # Cleanup thread
        self.cleanup_thread = None
        self.cleanup_interval = self.config.get('cleanup_interval', 60)
        self.running = False
        
        # Statistics
        self.cache_operations = 0
        self.invalidations = 0
        
        self.logger = logging.getLogger(__name__)
    
    def start_cleanup_thread(self):
        """Start the cleanup thread for expired entries"""
        if self.cleanup_thread is None:
            self.running = True
            self.cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
            self.cleanup_thread.start()
    
    def stop_cleanup_thread(self):
        """Stop the cleanup thread"""
        self.running = False
        if self.cleanup_thread:
            self.cleanup_thread.join(timeout=5)
    
    def _cleanup_loop(self):
        """Cleanup loop for expired entries"""
        while self.running:
            try:
                self._cleanup_expired()
                time.sleep(self.cleanup_interval)
            except Exception as e:
                self.logger.error(f"Error in cleanup loop: {e}")
    
    def _cleanup_expired(self):
        """Remove expired entries from cache"""
        current_time = time.time()
        expired_keys = []
        
        with self.memory_cache.lock:
            for key, entry in self.memory_cache.cache.items():
                if entry.ttl_seconds and (current_time - entry.created_at) > entry.ttl_seconds:
                    expired_keys.append(key)
        
        for key in expired_keys:
            self.memory_cache.delete(key)
    
    def _generate_key(self, key_parts: List[Any]) -> str:
        """Generate cache key from components"""
        key_str = "|".join(str(part) for part in key_parts)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, key: Union[str, List[Any]], default: Any = None) -> Any:
        """Get value from cache"""
        if isinstance(key, list):
            key = self._generate_key(key)
        
        self.cache_operations += 1
        
        # Try memory cache first
        value = self.memory_cache.get(key)
        if value is not None:
            return value
        
        return default
    
    def put(self, 
            key: Union[str, List[Any]], 
            value: Any, 
            ttl_seconds: Optional[float] = None,
            tags: List[str] = None,
            dependencies: List[str] = None) -> None:
        """Put value in cache"""
        if isinstance(key, list):
            key = self._generate_key(key)
        
        self.cache_operations += 1
        
        # Store in memory cache
        self.memory_cache.put(key, value, ttl_seconds, tags)
        
        # Track dependencies
        if dependencies:
            self.dependencies[key] = dependencies
        
        # Track tags
        if tags:
            for tag in tags:
                if tag not in self.tags_to_keys:
                    self.tags_to_keys[tag] = set()
                self.tags_to_keys[tag].add(key)
    
    def delete(self, key: Union[str, List[Any]]) -> bool:
        """Delete value from cache"""
        if isinstance(key, list):
            key = self._generate_key(key)
        
        return self.memory_cache.delete(key)
    
    def invalidate_by_tag(self, tag: str) -> int:
        """Invalidate all cache entries with a specific tag"""
        if tag not in self.tags_to_keys:
            return 0
        
        keys_to_invalidate = list(self.tags_to_keys[tag])
        count = 0
        
        for key in keys_to_invalidate:
            if self.memory_cache.delete(key):
                count += 1
        
        # Clean up tag tracking
        del self.tags_to_keys[tag]
        self.invalidations += count
        
        return count
    
    def invalidate_by_dependency(self, dependency: str) -> int:
        """Invalidate all cache entries that depend on a specific dependency"""
        keys_to_invalidate = []
        
        for key, deps in self.dependencies.items():
            if dependency in deps:
                keys_to_invalidate.append(key)
        
        count = 0
        for key in keys_to_invalidate:
            if self.memory_cache.delete(key):
                count += 1
                if key in self.dependencies:
                    del self.dependencies[key]
        
        self.invalidations += count
        return count
    
    def clear(self):
        """Clear all cache levels"""
        self.memory_cache.clear()
        self.dependencies.clear()
        self.tags_to_keys.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics"""
        memory_stats = self.memory_cache.get_stats()
        
        return {
            'memory_cache': memory_stats,
            'total_operations': self.cache_operations,
            'invalidations': self.invalidations,
            'dependencies_tracked': len(self.dependencies),
            'tags_tracked': len(self.tags_to_keys),
            'cleanup_running': self.running
        }

class CacheDecorator:
    """Decorator for automatic function result caching"""
    
    def __init__(self, 
                 cache: SmartCache,
                 ttl_seconds: Optional[float] = None,
                 tags: List[str] = None,
                 dependencies: List[str] = None,
                 key_generator: Optional[Callable] = None):
        self.cache = cache
        self.ttl_seconds = ttl_seconds
        self.tags = tags or []
        self.dependencies = dependencies
        self.key_generator = key_generator
    
    def __call__(self, func):
        def wrapper(*args, **kwargs):
            # Generate cache key
            if self.key_generator:
                cache_key = self.key_generator(*args, **kwargs)
            else:
                key_parts = [func.__name__] + list(args) + [f"{k}={v}" for k, v in sorted(kwargs.items())]
                cache_key = self.cache._generate_key(key_parts)
            
            # Try to get from cache
            cached_result = self.cache.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Execute function
            result = func(*args, **kwargs)
            
            # Store in cache
            self.cache.put(
                cache_key,
                result,
                ttl_seconds=self.ttl_seconds,
                tags=self.tags,
                dependencies=self.dependencies
            )
            
            return result
        
        return wrapper

# Application-specific caches
class BJJCacheManager:
    """BJJ-specific cache manager with domain knowledge"""
    
    def __init__(self):
        self.cache = SmartCache({
            'memory_max_size': 2000,
            'memory_default_ttl': 600,  # 10 minutes
            'cleanup_interval': 30
        })
        
        # Start cleanup
        self.cache.start_cleanup_thread()
        
        # Define cache tags
        self.TAGS = {
            'gestures': 'gestures',
            'matches': 'matches',
            'fighters': 'fighters',
            'scores': 'scores',
            'models': 'models',
            'frames': 'frames',
            'analytics': 'analytics'
        }
    
    def cache_gesture_detection(self, frame_hash: str, detection_result: Dict[str, Any]):
        """Cache gesture detection results"""
        self.cache.put(
            f"gesture:{frame_hash}",
            detection_result,
            ttl_seconds=300,  # 5 minutes
            tags=[self.TAGS['gestures'], self.TAGS['frames']]
        )
    
    def get_cached_gesture(self, frame_hash: str) -> Optional[Dict[str, Any]]:
        """Get cached gesture detection"""
        return self.cache.get(f"gesture:{frame_hash}")
    
    def cache_match_state(self, match_id: str, state: Dict[str, Any]):
        """Cache match state"""
        self.cache.put(
            f"match:{match_id}:state",
            state,
            ttl_seconds=60,  # 1 minute
            tags=[self.TAGS['matches'], self.TAGS['scores']],
            dependencies=[f"match:{match_id}"]
        )
    
    def get_cached_match_state(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Get cached match state"""
        return self.cache.get(f"match:{match_id}:state")
    
    def cache_fighter_stats(self, fighter_id: str, stats: Dict[str, Any]):
        """Cache fighter statistics"""
        self.cache.put(
            f"fighter:{fighter_id}:stats",
            stats,
            ttl_seconds=1800,  # 30 minutes
            tags=[self.TAGS['fighters'], self.TAGS['analytics']],
            dependencies=[f"fighter:{fighter_id}"]
        )
    
    def get_cached_fighter_stats(self, fighter_id: str) -> Optional[Dict[str, Any]]:
        """Get cached fighter statistics"""
        return self.cache.get(f"fighter:{fighter_id}:stats")
    
    def cache_model_prediction(self, model_hash: str, input_hash: str, prediction: Any):
        """Cache ML model predictions"""
        self.cache.put(
            f"model:{model_hash}:{input_hash}",
            prediction,
            ttl_seconds=900,  # 15 minutes
            tags=[self.TAGS['models']]
        )
    
    def get_cached_prediction(self, model_hash: str, input_hash: str) -> Optional[Any]:
        """Get cached model prediction"""
        return self.cache.get(f"model:{model_hash}:{input_hash}")
    
    def invalidate_match_data(self, match_id: str):
        """Invalidate all data related to a match"""
        return self.cache.invalidate_by_dependency(f"match:{match_id}")
    
    def invalidate_fighter_data(self, fighter_id: str):
        """Invalidate all data related to a fighter"""
        return self.cache.invalidate_by_dependency(f"fighter:{fighter_id}")
    
    def clear_gesture_cache(self):
        """Clear all gesture detection cache"""
        return self.cache.invalidate_by_tag(self.TAGS['gestures'])
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return self.cache.get_stats()

# Global cache instance
bjj_cache = BJJCacheManager()

def initialize_caching_system(config: Dict[str, Any] = None) -> BJJCacheManager:
    """Initialize the caching system"""
    global bjj_cache
    
    if config:
        bjj_cache = BJJCacheManager()
        # Apply custom config if needed
    
    return bjj_cache

# Convenience decorators
def cache_gesture_result(ttl_seconds: int = 300):
    """Decorator for caching gesture detection results"""
    return CacheDecorator(
        bjj_cache.cache,
        ttl_seconds=ttl_seconds,
        tags=[bjj_cache.TAGS['gestures']]
    )

def cache_match_result(ttl_seconds: int = 60):
    """Decorator for caching match-related results"""
    return CacheDecorator(
        bjj_cache.cache,
        ttl_seconds=ttl_seconds,
        tags=[bjj_cache.TAGS['matches']]
    )

def cache_analytics_result(ttl_seconds: int = 1800):
    """Decorator for caching analytics results"""
    return CacheDecorator(
        bjj_cache.cache,
        ttl_seconds=ttl_seconds,
        tags=[bjj_cache.TAGS['analytics']]
    )