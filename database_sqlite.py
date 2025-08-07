"""
SQLite Database Manager - Fallback for easy connectivity
No configuration needed, works out of the box
"""

import sqlite3
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import threading
import os
import logging

class SQLiteDatabase:
    """
    SQLite database manager - zero configuration needed
    """
    
    def __init__(self, db_path="bjj_scorekeeping.db"):
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)
        self._lock = threading.Lock()
        
        # Initialize database
        self._init_database()
        
    def _init_database(self):
        """Initialize database schema"""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Matches table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS matches (
                    id TEXT PRIMARY KEY,
                    fighter1_name TEXT,
                    fighter2_name TEXT,
                    fighter1_score INTEGER DEFAULT 0,
                    fighter2_score INTEGER DEFAULT 0,
                    fighter1_advantages INTEGER DEFAULT 0,
                    fighter2_advantages INTEGER DEFAULT 0,
                    fighter1_penalties INTEGER DEFAULT 0,
                    fighter2_penalties INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'not_started',
                    duration INTEGER DEFAULT 300,
                    time_remaining INTEGER DEFAULT 300,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Events table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    match_id TEXT,
                    event_type TEXT,
                    fighter TEXT,
                    points INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    detected_gesture TEXT,
                    confidence REAL,
                    frame_data TEXT,
                    FOREIGN KEY (match_id) REFERENCES matches(id)
                )
            ''')
            
            # Training data table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS training_data (
                    id TEXT PRIMARY KEY,
                    gesture_type TEXT,
                    image_data TEXT,
                    frame_data TEXT,
                    verified BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # System stats table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_stats (
                    id TEXT PRIMARY KEY,
                    detection_accuracy REAL,
                    total_detections INTEGER,
                    successful_detections INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            
    def create_match(self, fighter1: str, fighter2: str, duration: int = 300) -> str:
        """Create a new match"""
        match_id = str(uuid.uuid4())
        
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO matches (id, fighter1_name, fighter2_name, duration, time_remaining)
                VALUES (?, ?, ?, ?, ?)
            ''', (match_id, fighter1, fighter2, duration, duration))
            
            conn.commit()
            conn.close()
            
        return match_id
    
    def get_match(self, match_id: str) -> Optional[Dict]:
        """Get match by ID"""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM matches WHERE id = ?', (match_id,))
            row = cursor.fetchone()
            
            conn.close()
            
            if row:
                return dict(row)
            return None
    
    def update_score(self, match_id: str, fighter: str, points: int) -> bool:
        """Update match score"""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            if fighter == 'fighter1':
                cursor.execute('''
                    UPDATE matches 
                    SET fighter1_score = fighter1_score + ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                ''', (points, match_id))
            else:
                cursor.execute('''
                    UPDATE matches 
                    SET fighter2_score = fighter2_score + ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                ''', (points, match_id))
            
            conn.commit()
            success = cursor.rowcount > 0
            conn.close()
            
            return success
    
    def record_event(self, match_id: str, event_type: str, fighter: str, 
                    points: int = 0, gesture: str = None, confidence: float = 0.0) -> str:
        """Record a match event"""
        event_id = str(uuid.uuid4())
        
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO events (id, match_id, event_type, fighter, points, detected_gesture, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (event_id, match_id, event_type, fighter, points, gesture, confidence))
            
            conn.commit()
            conn.close()
            
        return event_id
    
    def get_match_events(self, match_id: str) -> List[Dict]:
        """Get all events for a match"""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM events 
                WHERE match_id = ? 
                ORDER BY timestamp DESC
            ''', (match_id,))
            
            rows = cursor.fetchall()
            conn.close()
            
            return [dict(row) for row in rows]
    
    def save_training_data(self, gesture_type: str, image_data: str, verified: bool = False) -> str:
        """Save training data"""
        data_id = str(uuid.uuid4())
        
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO training_data (id, gesture_type, image_data, verified)
                VALUES (?, ?, ?, ?)
            ''', (data_id, gesture_type, image_data, verified))
            
            conn.commit()
            conn.close()
            
        return data_id
    
    def update_system_stats(self, accuracy: float, total: int, successful: int):
        """Update system statistics"""
        stat_id = str(uuid.uuid4())
        
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO system_stats (id, detection_accuracy, total_detections, successful_detections)
                VALUES (?, ?, ?, ?)
            ''', (stat_id, accuracy, total, successful))
            
            conn.commit()
            conn.close()
    
    def get_latest_stats(self) -> Optional[Dict]:
        """Get latest system statistics"""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM system_stats 
                ORDER BY timestamp DESC 
                LIMIT 1
            ''')
            
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return dict(row)
            return None
    
    def test_connection(self) -> bool:
        """Test database connection"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT 1')
            conn.close()
            return True
        except Exception as e:
            self.logger.error(f"Database connection test failed: {e}")
            return False

# Global instance
db = SQLiteDatabase()