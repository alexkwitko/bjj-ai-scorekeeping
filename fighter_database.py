#!/usr/bin/env python3
"""
Fighter Database System
Comprehensive database for storing and managing fighter information
"""

import time
import threading
import sqlite3
import json
import uuid
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import defaultdict, deque
import logging
from datetime import datetime, timedelta
import hashlib
import os

class BeltRank(Enum):
    WHITE = "white"
    BLUE = "blue"
    PURPLE = "purple"
    BROWN = "brown"
    BLACK = "black"
    CORAL = "coral"
    RED = "red"

class AgeGroup(Enum):
    JUVENILE = "juvenile"
    ADULT = "adult"
    MASTER_1 = "master_1"
    MASTER_2 = "master_2"
    MASTER_3 = "master_3"
    MASTER_4 = "master_4"
    MASTER_5 = "master_5"

class FighterStatus(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    SUSPENDED = "suspended"
    RETIRED = "retired"

@dataclass
class FighterRecord:
    fighter_id: str
    first_name: str
    last_name: str
    belt_rank: BeltRank
    stripe_count: int = 0
    weight_class: Optional[str] = None
    age_group: AgeGroup = AgeGroup.ADULT
    team: Optional[str] = None
    coach: Optional[str] = None
    nationality: Optional[str] = None
    birth_date: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    status: FighterStatus = FighterStatus.ACTIVE
    ibjjf_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    notes: Optional[str] = None
    profile_image: Optional[str] = None
    social_media: Dict[str, str] = field(default_factory=dict)
    achievements: List[str] = field(default_factory=list)
    certifications: List[str] = field(default_factory=list)

@dataclass
class TeamRecord:
    team_id: str
    team_name: str
    head_coach: Optional[str] = None
    location: Optional[str] = None
    founded_year: Optional[int] = None
    website: Optional[str] = None
    contact_info: Dict[str, str] = field(default_factory=dict)
    active_fighters: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

@dataclass
class MatchHistory:
    match_id: str
    fighter_id: str
    opponent_id: str
    match_date: float
    tournament: Optional[str] = None
    division: Optional[str] = None
    result: Optional[str] = None  # win, loss, draw
    method: Optional[str] = None  # points, submission, disqualification
    points_scored: int = 0
    points_against: int = 0
    submission_type: Optional[str] = None
    match_duration: float = 0.0
    referee: Optional[str] = None
    notes: Optional[str] = None

class FighterDatabase:
    """Comprehensive fighter database management system"""
    
    def __init__(self, db_path: str = "fighter_database.db"):
        self.db_path = db_path
        self.db_lock = threading.RLock()
        
        # In-memory cache for frequently accessed data
        self.fighter_cache = {}  # fighter_id -> FighterRecord
        self.team_cache = {}     # team_id -> TeamRecord
        self.cache_ttl = 300     # 5 minutes
        self.cache_timestamps = {}
        
        # Search indices for fast lookups
        self.name_index = {}     # name -> fighter_id
        self.belt_index = defaultdict(list)  # belt_rank -> [fighter_ids]
        self.team_index = defaultdict(list)  # team -> [fighter_ids]
        
        # Database connection pool
        self.connection_pool = []
        self.pool_size = 5
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize database
        self._initialize_database()
        self._rebuild_indices()
    
    def _initialize_database(self):
        """Initialize the SQLite database with required tables"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # Fighters table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS fighters (
                        fighter_id TEXT PRIMARY KEY,
                        first_name TEXT NOT NULL,
                        last_name TEXT NOT NULL,
                        belt_rank TEXT NOT NULL,
                        stripe_count INTEGER DEFAULT 0,
                        weight_class TEXT,
                        age_group TEXT DEFAULT 'adult',
                        team TEXT,
                        coach TEXT,
                        nationality TEXT,
                        birth_date TEXT,
                        email TEXT,
                        phone TEXT,
                        status TEXT DEFAULT 'active',
                        ibjjf_id TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        notes TEXT,
                        profile_image TEXT,
                        social_media TEXT, -- JSON
                        achievements TEXT, -- JSON
                        certifications TEXT -- JSON
                    )
                ''')
                
                # Teams table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS teams (
                        team_id TEXT PRIMARY KEY,
                        team_name TEXT NOT NULL,
                        head_coach TEXT,
                        location TEXT,
                        founded_year INTEGER,
                        website TEXT,
                        contact_info TEXT, -- JSON
                        active_fighters INTEGER DEFAULT 0,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                ''')
                
                # Match history table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS match_history (
                        match_id TEXT PRIMARY KEY,
                        fighter_id TEXT NOT NULL,
                        opponent_id TEXT,
                        match_date REAL NOT NULL,
                        tournament TEXT,
                        division TEXT,
                        result TEXT,
                        method TEXT,
                        points_scored INTEGER DEFAULT 0,
                        points_against INTEGER DEFAULT 0,
                        submission_type TEXT,
                        match_duration REAL DEFAULT 0.0,
                        referee TEXT,
                        notes TEXT,
                        FOREIGN KEY (fighter_id) REFERENCES fighters (fighter_id),
                        FOREIGN KEY (opponent_id) REFERENCES fighters (fighter_id)
                    )
                ''')
                
                # Create indices for better performance
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_fighters_belt ON fighters(belt_rank)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_fighters_team ON fighters(team)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_fighters_status ON fighters(status)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_fighters_name ON fighters(last_name, first_name)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_match_fighter ON match_history(fighter_id)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_match_date ON match_history(match_date)')
                
                conn.commit()
                self.logger.info("Database initialized successfully")
                
        except Exception as e:
            self.logger.error(f"Error initializing database: {e}")
            raise
    
    def _get_db_connection(self):
        """Get a database connection from the pool or create a new one"""
        with self.db_lock:
            if self.connection_pool:
                return self.connection_pool.pop()
            else:
                conn = sqlite3.connect(self.db_path, check_same_thread=False)
                conn.row_factory = sqlite3.Row  # Enable dict-like access
                return conn
    
    def _return_connection(self, conn):
        """Return a connection to the pool"""
        with self.db_lock:
            if len(self.connection_pool) < self.pool_size:
                self.connection_pool.append(conn)
            else:
                conn.close()
    
    def add_fighter(self, fighter_data: Dict[str, Any]) -> bool:
        """Add a new fighter to the database"""
        try:
            # Generate fighter ID if not provided
            if 'fighter_id' not in fighter_data:
                fighter_data['fighter_id'] = self._generate_fighter_id(
                    fighter_data['first_name'], 
                    fighter_data['last_name']
                )
            
            # Create fighter record
            fighter = FighterRecord(
                fighter_id=fighter_data['fighter_id'],
                first_name=fighter_data['first_name'],
                last_name=fighter_data['last_name'],
                belt_rank=BeltRank(fighter_data.get('belt_rank', 'white')),
                stripe_count=fighter_data.get('stripe_count', 0),
                weight_class=fighter_data.get('weight_class'),
                age_group=AgeGroup(fighter_data.get('age_group', 'adult')),
                team=fighter_data.get('team'),
                coach=fighter_data.get('coach'),
                nationality=fighter_data.get('nationality'),
                birth_date=fighter_data.get('birth_date'),
                email=fighter_data.get('email'),
                phone=fighter_data.get('phone'),
                status=FighterStatus(fighter_data.get('status', 'active')),
                ibjjf_id=fighter_data.get('ibjjf_id'),
                notes=fighter_data.get('notes'),
                profile_image=fighter_data.get('profile_image'),
                social_media=fighter_data.get('social_media', {}),
                achievements=fighter_data.get('achievements', []),
                certifications=fighter_data.get('certifications', [])
            )
            
            # Insert into database
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO fighters (
                        fighter_id, first_name, last_name, belt_rank, stripe_count,
                        weight_class, age_group, team, coach, nationality, birth_date,
                        email, phone, status, ibjjf_id, created_at, updated_at,
                        notes, profile_image, social_media, achievements, certifications
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    fighter.fighter_id, fighter.first_name, fighter.last_name,
                    fighter.belt_rank.value, fighter.stripe_count, fighter.weight_class,
                    fighter.age_group.value, fighter.team, fighter.coach, fighter.nationality,
                    fighter.birth_date, fighter.email, fighter.phone, fighter.status.value,
                    fighter.ibjjf_id, fighter.created_at, fighter.updated_at, fighter.notes,
                    fighter.profile_image, json.dumps(fighter.social_media),
                    json.dumps(fighter.achievements), json.dumps(fighter.certifications)
                ))
                conn.commit()
            
            # Update cache and indices
            self._update_fighter_cache(fighter)
            self._update_indices_for_fighter(fighter)
            
            self.logger.info(f"Added fighter: {fighter.fighter_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error adding fighter: {e}")
            return False
    
    def get_fighter(self, fighter_id: str) -> Optional[FighterRecord]:
        """Get a fighter by ID"""
        try:
            # Check cache first
            if self._is_cache_valid(fighter_id):
                return self.fighter_cache[fighter_id]
            
            # Query database
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM fighters WHERE fighter_id = ?', (fighter_id,))
                row = cursor.fetchone()
                
                if row:
                    fighter = self._row_to_fighter(row)
                    self._update_fighter_cache(fighter)
                    return fighter
                
                return None
                
        except Exception as e:
            self.logger.error(f"Error getting fighter {fighter_id}: {e}")
            return None
    
    def update_fighter(self, fighter_id: str, updates: Dict[str, Any]) -> bool:
        """Update a fighter's information"""
        try:
            updates['updated_at'] = time.time()
            
            # Build UPDATE query dynamically
            set_clauses = []
            values = []
            
            for key, value in updates.items():
                if key in ['social_media', 'achievements', 'certifications']:
                    # JSON fields
                    set_clauses.append(f"{key} = ?")
                    values.append(json.dumps(value))
                elif key in ['belt_rank', 'age_group', 'status']:
                    # Enum fields
                    set_clauses.append(f"{key} = ?")
                    values.append(value.value if hasattr(value, 'value') else value)
                else:
                    set_clauses.append(f"{key} = ?")
                    values.append(value)
            
            values.append(fighter_id)
            
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"UPDATE fighters SET {', '.join(set_clauses)} WHERE fighter_id = ?",
                    values
                )
                conn.commit()
                
                if cursor.rowcount > 0:
                    # Invalidate cache
                    if fighter_id in self.fighter_cache:
                        del self.fighter_cache[fighter_id]
                    
                    self.logger.info(f"Updated fighter: {fighter_id}")
                    return True
                
                return False
                
        except Exception as e:
            self.logger.error(f"Error updating fighter {fighter_id}: {e}")
            return False
    
    def delete_fighter(self, fighter_id: str) -> bool:
        """Delete a fighter from the database"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # Delete from fighters table
                cursor.execute('DELETE FROM fighters WHERE fighter_id = ?', (fighter_id,))
                
                # Delete match history
                cursor.execute('DELETE FROM match_history WHERE fighter_id = ? OR opponent_id = ?', 
                             (fighter_id, fighter_id))
                
                conn.commit()
                
                if cursor.rowcount > 0:
                    # Remove from cache and indices
                    if fighter_id in self.fighter_cache:
                        del self.fighter_cache[fighter_id]
                    
                    self._rebuild_indices()
                    self.logger.info(f"Deleted fighter: {fighter_id}")
                    return True
                
                return False
                
        except Exception as e:
            self.logger.error(f"Error deleting fighter {fighter_id}: {e}")
            return False
    
    def search_fighters(self, **criteria) -> List[FighterRecord]:
        """Search fighters based on various criteria"""
        try:
            where_clauses = []
            values = []
            
            # Build WHERE clauses
            if 'name' in criteria:
                name = criteria['name'].lower()
                where_clauses.append("(LOWER(first_name) LIKE ? OR LOWER(last_name) LIKE ?)")
                values.extend([f"%{name}%", f"%{name}%"])
            
            if 'belt_rank' in criteria:
                where_clauses.append("belt_rank = ?")
                values.append(criteria['belt_rank'])
            
            if 'team' in criteria:
                where_clauses.append("team = ?")
                values.append(criteria['team'])
            
            if 'status' in criteria:
                where_clauses.append("status = ?")
                values.append(criteria['status'])
            
            if 'weight_class' in criteria:
                where_clauses.append("weight_class = ?")
                values.append(criteria['weight_class'])
            
            if 'age_group' in criteria:
                where_clauses.append("age_group = ?")
                values.append(criteria['age_group'])
            
            # Build query
            query = "SELECT * FROM fighters"
            if where_clauses:
                query += " WHERE " + " AND ".join(where_clauses)
            
            query += " ORDER BY last_name, first_name"
            
            # Limit results
            limit = criteria.get('limit', 100)
            query += f" LIMIT {limit}"
            
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, values)
                rows = cursor.fetchall()
                
                return [self._row_to_fighter(row) for row in rows]
                
        except Exception as e:
            self.logger.error(f"Error searching fighters: {e}")
            return []
    
    def add_team(self, team_data: Dict[str, Any]) -> bool:
        """Add a new team to the database"""
        try:
            # Generate team ID if not provided
            if 'team_id' not in team_data:
                team_data['team_id'] = self._generate_team_id(team_data['team_name'])
            
            team = TeamRecord(
                team_id=team_data['team_id'],
                team_name=team_data['team_name'],
                head_coach=team_data.get('head_coach'),
                location=team_data.get('location'),
                founded_year=team_data.get('founded_year'),
                website=team_data.get('website'),
                contact_info=team_data.get('contact_info', {})
            )
            
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO teams (
                        team_id, team_name, head_coach, location, founded_year,
                        website, contact_info, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    team.team_id, team.team_name, team.head_coach, team.location,
                    team.founded_year, team.website, json.dumps(team.contact_info),
                    team.created_at, team.updated_at
                ))
                conn.commit()
            
            self.logger.info(f"Added team: {team.team_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error adding team: {e}")
            return False
    
    def get_teams(self, limit: int = 100) -> List[TeamRecord]:
        """Get all teams"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM teams ORDER BY team_name LIMIT ?', (limit,))
                rows = cursor.fetchall()
                
                teams = []
                for row in rows:
                    team = TeamRecord(
                        team_id=row['team_id'],
                        team_name=row['team_name'],
                        head_coach=row['head_coach'],
                        location=row['location'],
                        founded_year=row['founded_year'],
                        website=row['website'],
                        contact_info=json.loads(row['contact_info'] or '{}'),
                        active_fighters=row['active_fighters'],
                        created_at=row['created_at'],
                        updated_at=row['updated_at']
                    )
                    teams.append(team)
                
                return teams
                
        except Exception as e:
            self.logger.error(f"Error getting teams: {e}")
            return []
    
    def add_match_record(self, match_data: Dict[str, Any]) -> bool:
        """Add a match record to the database"""
        try:
            match = MatchHistory(
                match_id=match_data.get('match_id', str(uuid.uuid4())),
                fighter_id=match_data['fighter_id'],
                opponent_id=match_data.get('opponent_id'),
                match_date=match_data.get('match_date', time.time()),
                tournament=match_data.get('tournament'),
                division=match_data.get('division'),
                result=match_data.get('result'),
                method=match_data.get('method'),
                points_scored=match_data.get('points_scored', 0),
                points_against=match_data.get('points_against', 0),
                submission_type=match_data.get('submission_type'),
                match_duration=match_data.get('match_duration', 0.0),
                referee=match_data.get('referee'),
                notes=match_data.get('notes')
            )
            
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO match_history (
                        match_id, fighter_id, opponent_id, match_date, tournament,
                        division, result, method, points_scored, points_against,
                        submission_type, match_duration, referee, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    match.match_id, match.fighter_id, match.opponent_id, match.match_date,
                    match.tournament, match.division, match.result, match.method,
                    match.points_scored, match.points_against, match.submission_type,
                    match.match_duration, match.referee, match.notes
                ))
                conn.commit()
            
            self.logger.info(f"Added match record: {match.match_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error adding match record: {e}")
            return False
    
    def get_fighter_matches(self, fighter_id: str, limit: int = 50) -> List[MatchHistory]:
        """Get match history for a fighter"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM match_history 
                    WHERE fighter_id = ? OR opponent_id = ?
                    ORDER BY match_date DESC 
                    LIMIT ?
                ''', (fighter_id, fighter_id, limit))
                
                rows = cursor.fetchall()
                
                matches = []
                for row in rows:
                    match = MatchHistory(
                        match_id=row['match_id'],
                        fighter_id=row['fighter_id'],
                        opponent_id=row['opponent_id'],
                        match_date=row['match_date'],
                        tournament=row['tournament'],
                        division=row['division'],
                        result=row['result'],
                        method=row['method'],
                        points_scored=row['points_scored'],
                        points_against=row['points_against'],
                        submission_type=row['submission_type'],
                        match_duration=row['match_duration'],
                        referee=row['referee'],
                        notes=row['notes']
                    )
                    matches.append(match)
                
                return matches
                
        except Exception as e:
            self.logger.error(f"Error getting matches for fighter {fighter_id}: {e}")
            return []
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                
                # Total fighters
                cursor.execute('SELECT COUNT(*) as count FROM fighters')
                total_fighters = cursor.fetchone()['count']
                
                # Active fighters
                cursor.execute("SELECT COUNT(*) as count FROM fighters WHERE status = 'active'")
                active_fighters = cursor.fetchone()['count']
                
                # Total teams
                cursor.execute('SELECT COUNT(*) as count FROM teams')
                total_teams = cursor.fetchone()['count']
                
                # Total matches
                cursor.execute('SELECT COUNT(*) as count FROM match_history')
                total_matches = cursor.fetchone()['count']
                
                # Fighters by belt
                cursor.execute('SELECT belt_rank, COUNT(*) as count FROM fighters GROUP BY belt_rank')
                belt_distribution = {row['belt_rank']: row['count'] for row in cursor.fetchall()}
                
                return {
                    'total_fighters': total_fighters,
                    'active_fighters': active_fighters,
                    'total_teams': total_teams,
                    'total_matches': total_matches,
                    'belt_distribution': belt_distribution,
                    'cache_size': len(self.fighter_cache)
                }
                
        except Exception as e:
            self.logger.error(f"Error getting database stats: {e}")
            return {}
    
    def _generate_fighter_id(self, first_name: str, last_name: str) -> str:
        """Generate a unique fighter ID"""
        base_id = f"{first_name.lower()}_{last_name.lower()}".replace(" ", "_")
        unique_suffix = str(int(time.time() * 1000))[-6:]
        return f"{base_id}_{unique_suffix}"
    
    def _generate_team_id(self, team_name: str) -> str:
        """Generate a unique team ID"""
        base_id = team_name.lower().replace(" ", "_").replace(".", "")
        unique_suffix = str(int(time.time() * 1000))[-4:]
        return f"{base_id}_{unique_suffix}"
    
    def _row_to_fighter(self, row) -> FighterRecord:
        """Convert database row to FighterRecord"""
        return FighterRecord(
            fighter_id=row['fighter_id'],
            first_name=row['first_name'],
            last_name=row['last_name'],
            belt_rank=BeltRank(row['belt_rank']),
            stripe_count=row['stripe_count'],
            weight_class=row['weight_class'],
            age_group=AgeGroup(row['age_group']),
            team=row['team'],
            coach=row['coach'],
            nationality=row['nationality'],
            birth_date=row['birth_date'],
            email=row['email'],
            phone=row['phone'],
            status=FighterStatus(row['status']),
            ibjjf_id=row['ibjjf_id'],
            created_at=row['created_at'],
            updated_at=row['updated_at'],
            notes=row['notes'],
            profile_image=row['profile_image'],
            social_media=json.loads(row['social_media'] or '{}'),
            achievements=json.loads(row['achievements'] or '[]'),
            certifications=json.loads(row['certifications'] or '[]')
        )
    
    def _update_fighter_cache(self, fighter: FighterRecord):
        """Update the fighter cache"""
        self.fighter_cache[fighter.fighter_id] = fighter
        self.cache_timestamps[fighter.fighter_id] = time.time()
    
    def _is_cache_valid(self, fighter_id: str) -> bool:
        """Check if cache entry is valid"""
        if fighter_id not in self.fighter_cache:
            return False
        
        timestamp = self.cache_timestamps.get(fighter_id, 0)
        return time.time() - timestamp < self.cache_ttl
    
    def _update_indices_for_fighter(self, fighter: FighterRecord):
        """Update search indices for a fighter"""
        # Name index
        full_name = f"{fighter.first_name} {fighter.last_name}".lower()
        self.name_index[full_name] = fighter.fighter_id
        
        # Belt index
        self.belt_index[fighter.belt_rank.value].append(fighter.fighter_id)
        
        # Team index
        if fighter.team:
            self.team_index[fighter.team].append(fighter.fighter_id)
    
    def _rebuild_indices(self):
        """Rebuild search indices from database"""
        try:
            self.name_index.clear()
            self.belt_index.clear()
            self.team_index.clear()
            
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT fighter_id, first_name, last_name, belt_rank, team FROM fighters')
                
                for row in cursor.fetchall():
                    # Name index
                    full_name = f"{row['first_name']} {row['last_name']}".lower()
                    self.name_index[full_name] = row['fighter_id']
                    
                    # Belt index
                    self.belt_index[row['belt_rank']].append(row['fighter_id'])
                    
                    # Team index
                    if row['team']:
                        self.team_index[row['team']].append(row['fighter_id'])
                        
        except Exception as e:
            self.logger.error(f"Error rebuilding indices: {e}")
    
    def close(self):
        """Close database connections"""
        with self.db_lock:
            for conn in self.connection_pool:
                conn.close()
            self.connection_pool.clear()

# Global database instance
fighter_database = FighterDatabase()

def initialize_fighter_database(db_path: str = None) -> FighterDatabase:
    """Initialize the fighter database system"""
    global fighter_database
    if db_path:
        fighter_database = FighterDatabase(db_path)
    else:
        fighter_database = FighterDatabase()
    return fighter_database