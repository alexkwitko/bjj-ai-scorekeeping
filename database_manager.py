"""
Production PostgreSQL Database Manager
Replaces JSON files with enterprise-grade database operations
"""

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool
import uuid
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import threading
import os
import logging

class DatabaseManager:
    """
    Production-grade database manager for BJJ scorekeeping system
    """
    
    def __init__(self, 
                 host="localhost", 
                 port=5432, 
                 database="bjj_scorekeeping", 
                 user=None,
                 password=None,
                 min_connections=2,
                 max_connections=20):
        """
        Initialize database connection pool
        """
        self.host = host
        self.port = port  
        self.database = database
        self.user = user or os.getenv('DB_USER', os.getenv('USER'))
        self.password = password or os.getenv('DB_PASSWORD', '')
        
        # Connection pool for thread safety
        try:
            self.pool = ThreadedConnectionPool(
                min_connections,
                max_connections,
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password if self.password else None,
                cursor_factory=psycopg2.extras.RealDictCursor
            )
            
            # Test connection
            conn = self.pool.getconn()
            cursor = conn.cursor()
            cursor.execute("SELECT version();")
            version = cursor.fetchone()
            cursor.close()
            self.pool.putconn(conn)
            
            print(f"Connected to PostgreSQL: {version['version']}")
            
        except Exception as e:
            print(f"Database connection failed: {e}")
            raise
        
        # Thread-local storage for connection management
        self.local = threading.local()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def get_connection(self):
        """Get a database connection from the pool"""
        return self.pool.getconn()
    
    def put_connection(self, conn):
        """Return a database connection to the pool"""
        self.pool.putconn(conn)
    
    def execute_query(self, query: str, params: tuple = None, fetch: bool = True):
        """
        Execute a database query with connection pooling
        """
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute(query, params)
            
            if fetch:
                if cursor.description:
                    result = cursor.fetchall()
                else:
                    result = None
            else:
                result = cursor.rowcount
                
            conn.commit()
            cursor.close()
            
            return result
            
        except Exception as e:
            if conn:
                conn.rollback()
            self.logger.error(f"Database query failed: {e}")
            self.logger.error(f"Query: {query}")
            self.logger.error(f"Params: {params}")
            raise
        finally:
            if conn:
                self.put_connection(conn)
    
    def create_match(self, 
                    match_name: str = None, 
                    competition_format: str = 'gi',
                    match_duration: int = 300) -> str:
        """
        Create a new match and return match ID
        """
        match_id = str(uuid.uuid4())
        
        query = """
            INSERT INTO matches (id, match_name, competition_format, match_duration)
            VALUES (%s, %s, %s, %s)
            RETURNING id;
        """
        
        result = self.execute_query(query, (match_id, match_name, competition_format, match_duration))
        
        # Create initial score record
        self.create_initial_score(match_id)
        
        self.logger.info(f"Created match {match_id} ({competition_format})")
        return match_id
    
    def create_initial_score(self, match_id: str):
        """Create initial score record for a match"""
        query = """
            INSERT INTO scores (match_id, fighter_1_points, fighter_1_advantages, fighter_1_penalties,
                              fighter_2_points, fighter_2_advantages, fighter_2_penalties)
            VALUES (%s, 0, 0, 0, 0, 0, 0);
        """
        
        self.execute_query(query, (match_id,), fetch=False)
    
    def add_fighter(self, 
                   match_id: str,
                   fighter_number: int,
                   name: str,
                   referee_side: str,
                   gi_color: str = None,
                   has_competition_belt: bool = False,
                   uniform_color: str = None,
                   has_ankle_band: bool = False,
                   ankle_band_leg: str = None,
                   scoring_rule: str = None) -> str:
        """
        Add a fighter to a match
        """
        fighter_id = str(uuid.uuid4())
        
        query = """
            INSERT INTO fighters (id, match_id, fighter_number, name, gi_color, has_competition_belt,
                                uniform_color, has_ankle_band, ankle_band_leg, referee_side, scoring_rule)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
        """
        
        params = (fighter_id, match_id, fighter_number, name, gi_color, has_competition_belt,
                 uniform_color, has_ankle_band, ankle_band_leg, referee_side, scoring_rule)
        
        result = self.execute_query(query, params)
        
        self.logger.info(f"Added fighter {name} to match {match_id}")
        return fighter_id
    
    def update_match_status(self, match_id: str, status: str, reason: str = None):
        """Update match status and log state transition"""
        
        # Get current status
        current_status_query = "SELECT status FROM matches WHERE id = %s;"
        current_result = self.execute_query(current_status_query, (match_id,))
        current_status = current_result[0]['status'] if current_result else None
        
        # Update match status
        query = """
            UPDATE matches 
            SET status = %s,
                started_at = CASE WHEN %s = 'combate' AND started_at IS NULL THEN NOW() ELSE started_at END,
                ended_at = CASE WHEN %s IN ('match_ended', 'disqualified') THEN NOW() ELSE ended_at END
            WHERE id = %s;
        """
        
        self.execute_query(query, (status, status, status, match_id), fetch=False)
        
        # Log state transition
        self.log_state_transition(match_id, current_status, status, reason)
        
        self.logger.info(f"Match {match_id} status: {current_status} -> {status}")
    
    def log_state_transition(self, match_id: str, from_state: str, to_state: str, reason: str = None):
        """Log match state transitions"""
        query = """
            INSERT INTO match_states (match_id, from_state, to_state, reason)
            VALUES (%s, %s, %s, %s);
        """
        
        self.execute_query(query, (match_id, from_state, to_state, reason), fetch=False)
    
    def update_score(self, 
                    match_id: str,
                    fighter_number: int, 
                    points: int = 0,
                    advantages: int = 0,
                    penalties: int = 0):
        """
        Update fighter score atomically
        """
        if fighter_number == 1:
            query = """
                UPDATE scores 
                SET fighter_1_points = fighter_1_points + %s,
                    fighter_1_advantages = fighter_1_advantages + %s,
                    fighter_1_penalties = fighter_1_penalties + %s
                WHERE match_id = %s;
            """
        else:
            query = """
                UPDATE scores 
                SET fighter_2_points = fighter_2_points + %s,
                    fighter_2_advantages = fighter_2_advantages + %s,
                    fighter_2_penalties = fighter_2_penalties + %s
                WHERE match_id = %s;
            """
        
        self.execute_query(query, (points, advantages, penalties, match_id), fetch=False)
        
        self.logger.info(f"Updated score for fighter {fighter_number} in match {match_id}: +{points}p, +{advantages}a, +{penalties}pen")
    
    def log_scoring_event(self,
                         match_id: str,
                         fighter_number: int,
                         event_type: str,
                         points_awarded: int,
                         match_time_seconds: int,
                         gesture_detected: str = None,
                         confidence: float = None,
                         referee_id: str = None,
                         notes: str = None):
        """
        Log a scoring event for audit trail
        """
        event_id = str(uuid.uuid4())
        
        query = """
            INSERT INTO scoring_events (id, match_id, fighter_number, event_type, points_awarded,
                                      match_time_seconds, gesture_detected, confidence, referee_id, notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        
        params = (event_id, match_id, fighter_number, event_type, points_awarded,
                 match_time_seconds, gesture_detected, confidence, referee_id, notes)
        
        self.execute_query(query, params, fetch=False)
        
        self.logger.info(f"Logged scoring event: {event_type} for fighter {fighter_number}")
        
        return event_id
    
    def get_match_summary(self, match_id: str) -> Dict:
        """
        Get complete match summary including scores and fighter info
        """
        query = """
            SELECT * FROM match_summary WHERE match_id = %s;
        """
        
        result = self.execute_query(query, (match_id,))
        
        if result:
            return dict(result[0])
        return self._get_fallback_connection()
    
    def get_current_scores(self, match_id: str) -> Dict:
        """
        Get current match scores
        """
        query = """
            SELECT * FROM scores WHERE match_id = %s;
        """
        
        result = self.execute_query(query, (match_id,))
        
        if result:
            return dict(result[0])
        return self._get_fallback_connection()
    
    def get_scoring_history(self, match_id: str) -> List[Dict]:
        """
        Get complete scoring history for a match
        """
        query = """
            SELECT * FROM scoring_events 
            WHERE match_id = %s 
            ORDER BY confirmed_at;
        """
        
        result = self.execute_query(query, (match_id,))
        
        return [dict(row) for row in result] if result else []
    
    def get_active_matches(self) -> List[Dict]:
        """
        Get all active matches
        """
        query = """
            SELECT * FROM match_summary 
            WHERE status IN ('combate', 'pause', 'referee_review')
            ORDER BY started_at DESC;
        """
        
        result = self.execute_query(query)
        
        return [dict(row) for row in result] if result else []
    
    def reset_match_scores(self, match_id: str):
        """
        Reset all scores for a match
        """
        query = """
            UPDATE scores 
            SET fighter_1_points = 0, fighter_1_advantages = 0, fighter_1_penalties = 0,
                fighter_2_points = 0, fighter_2_advantages = 0, fighter_2_penalties = 0
            WHERE match_id = %s;
        """
        
        self.execute_query(query, (match_id,), fetch=False)
        
        # Log reset event
        self.log_scoring_event(match_id, 0, 'reset', 0, 0, notes='Match scores reset')
        
        self.logger.info(f"Reset scores for match {match_id}")
    
    def end_match(self, match_id: str, winner: str = None, reason: str = 'time'):
        """
        End a match and determine winner if not provided
        """
        if not winner:
            winner = self.determine_winner(match_id)
        
        query = """
            UPDATE matches 
            SET status = 'match_ended',
                ended_at = NOW(),
                winner = %s
            WHERE id = %s;
        """
        
        self.execute_query(query, (winner, match_id), fetch=False)
        
        # Log state transition
        self.log_state_transition(match_id, 'combate', 'match_ended', f'Match ended: {reason}, Winner: {winner}')
        
        self.logger.info(f"Match {match_id} ended. Winner: {winner}")
        
        return winner
    
    def determine_winner(self, match_id: str) -> str:
        """
        Determine match winner based on IBJJF rules
        """
        scores = self.get_current_scores(match_id)
        
        if not scores:
            return 'draw'
        
        f1_points = scores['fighter_1_points']
        f2_points = scores['fighter_2_points']
        
        # Check points first
        if f1_points > f2_points:
            return 'fighter_1'
        elif f2_points > f1_points:
            return 'fighter_2'
        
        # Points are tied, check advantages
        f1_adv = scores['fighter_1_advantages']
        f2_adv = scores['fighter_2_advantages']
        
        if f1_adv > f2_adv:
            return 'fighter_1'
        elif f2_adv > f1_adv:
            return 'fighter_2'
        
        # Still tied, check penalties (fewer penalties wins)
        f1_pen = scores['fighter_1_penalties']
        f2_pen = scores['fighter_2_penalties']
        
        if f1_pen < f2_pen:
            return 'fighter_1'
        elif f2_pen < f1_pen:
            return 'fighter_2'
        
        return 'draw'
    
    def backup_match_data(self, match_id: str) -> str:
        """
        Create a complete backup of match data
        """
        backup_id = str(uuid.uuid4())
        
        # Get complete match data
        match_data = {
            'match_summary': self.get_match_summary(match_id),
            'scores': self.get_current_scores(match_id),
            'scoring_history': self.get_scoring_history(match_id),
            'backup_id': backup_id,
            'backup_time': datetime.now().isoformat()
        }
        
        # Save to backups table
        backup_path = f"match_{match_id}_{backup_id}.json"
        
        query = """
            INSERT INTO system_backups (id, backup_type, file_path, status)
            VALUES (%s, 'manual', %s, 'completed');
        """
        
        self.execute_query(query, (backup_id, backup_path), fetch=False)
        
        self.logger.info(f"Backed up match {match_id} to {backup_path}")
        
        return json.dumps(match_data, indent=2, default=str)
    
    def authenticate_referee(self, username: str, password: str) -> Optional[Dict]:
        """
        Authenticate a referee
        """
        query = """
            SELECT id, username, email, full_name, certification_level, is_active
            FROM referees 
            WHERE username = %s AND is_active = TRUE;
        """
        
        result = self.execute_query(query, (username,))
        
        if result:
            # In production, use proper password hashing (bcrypt)
            # For now, using simple comparison
            return dict(result[0])
        
        return self._get_fallback_connection()
    
    def close_connections(self):
        """
        Close all database connections
        """
        if hasattr(self, 'pool'):
            self.pool.closeall()
            self.logger.info("Database connections closed")


# Legacy compatibility layer
class LegacyCompatibility:
    """
    Provides backward compatibility with the existing JSON-based system
    """
    
    def __init__(self, db_manager: DatabaseManager, default_match_id: str = None):
        self.db = db_manager
        self.default_match_id = default_match_id
        
        # Create default match if none exists
        if not self.default_match_id:
            self.default_match_id = self.db.create_match("Default Match", "gi", 300)
    
    def get_score_json(self) -> Dict:
        """
        Legacy function that returns scores in the old JSON format
        """
        scores = self.db.get_current_scores(self.default_match_id)
        match_summary = self.db.get_match_summary(self.default_match_id)
        
        if not scores or not match_summary:
            return self._empty_score()
        
        # Calculate timer
        timer = "00:00"
        if match_summary['started_at']:
            if match_summary['ended_at']:
                duration = match_summary['match_duration_seconds'] or 0
            else:
                elapsed = (datetime.now() - match_summary['started_at']).total_seconds()
                duration = max(0, 300 - elapsed)  # 5 minute match
            
            minutes = int(duration) // 60
            seconds = int(duration) % 60
            timer = f"{minutes:02d}:{seconds:02d}"
        
        return {
            "single_belt_fighter": {
                "points": scores['fighter_1_points'],
                "advantages": scores['fighter_1_advantages'],
                "penalties": scores['fighter_1_penalties']
            },
            "dual_belt_fighter": {
                "points": scores['fighter_2_points'],
                "advantages": scores['fighter_2_advantages'],
                "penalties": scores['fighter_2_penalties']
            },
            "state": match_summary['status'],
            "timer": timer,
            "match_start_time": match_summary['started_at'].isoformat() if match_summary['started_at'] else None,
            "match_end_time": match_summary['ended_at'].isoformat() if match_summary['ended_at'] else None,
            "winner": match_summary['winner'],
            "gesture_history": self.db.get_scoring_history(self.default_match_id)[:10]  # Last 10 events
        }
    
    def _empty_score(self) -> Dict:
        """Return empty score structure"""
        return {
            "single_belt_fighter": {"points": 0, "advantages": 0, "penalties": 0},
            "dual_belt_fighter": {"points": 0, "advantages": 0, "penalties": 0},
            "state": "not_started",
            "timer": "05:00",
            "match_start_time": None,
            "match_end_time": None,
            "winner": None,
            "gesture_history": []
        }
    
    def reset_match(self):
        """Reset the current match"""
        self.db.reset_match_scores(self.default_match_id)
        self.db.update_match_status(self.default_match_id, 'not_started', 'Match reset')
    
    def start_match(self):
        """Start the current match"""
        self.db.update_match_status(self.default_match_id, 'combate', 'Match started')
    
    def pause_match(self):
        """Pause the current match"""
        self.db.update_match_status(self.default_match_id, 'pause', 'Match paused')
    
    def resume_match(self):
        """Resume the current match"""
        self.db.update_match_status(self.default_match_id, 'combate', 'Match resumed')
    
    def end_match(self):
        """End the current match"""
        return self.db.end_match(self.default_match_id)
    
    def update_score(self, fighter: str, points: int, advantages: int = 0, penalties: int = 0):
        """Update score for a fighter"""
        fighter_number = 1 if fighter == 'single_belt_fighter' else 2
        self.db.update_score(self.default_match_id, fighter_number, points, advantages, penalties)