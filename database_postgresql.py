"""
PostgreSQL Database Integration
Enhanced database connectivity with PostgreSQL support
"""

import os
import psycopg2
import psycopg2.extras
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import threading
from contextlib import contextmanager
from urllib.parse import urlparse

@dataclass
class DatabaseConfig:
    """Database configuration"""
    host: str = "localhost"
    port: int = 5432
    database: str = "bjj_scoring"
    username: str = "postgres"
    password: str = ""
    ssl_mode: str = "prefer"
    connection_timeout: int = 30
    max_connections: int = 20
    min_connections: int = 2

class PostgreSQLDatabase:
    """
    Enhanced PostgreSQL database manager
    Handles connections, migrations, and high-level operations
    """
    
    def __init__(self, config: DatabaseConfig = None, connection_url: str = None):
        self.logger = logging.getLogger(__name__)
        
        # Configure database connection
        if connection_url:
            self.config = self._parse_connection_url(connection_url)
        elif config:
            self.config = config
        else:
            self.config = self._get_default_config()
        
        # Connection pool
        self.connection_pool = []
        self.pool_lock = threading.Lock()
        self.active_connections = 0
        
        # Connection string
        self.connection_string = self._build_connection_string()
        
        # Initialize database
        self._initialize_database()
        
        # Start connection monitor
        self.monitor_thread = threading.Thread(target=self._connection_monitor, daemon=True)
        self.monitor_thread.start()
    
    def _get_default_config(self) -> DatabaseConfig:
        """Get default configuration from environment variables"""
        
        return DatabaseConfig(
            host=os.getenv('DB_HOST', 'localhost'),
            port=int(os.getenv('DB_PORT', '5432')),
            database=os.getenv('DB_NAME', 'bjj_scoring'),
            username=os.getenv('DB_USER', 'postgres'),
            password=os.getenv('DB_PASSWORD', ''),
            ssl_mode=os.getenv('DB_SSL_MODE', 'prefer'),
            connection_timeout=int(os.getenv('DB_TIMEOUT', '30')),
            max_connections=int(os.getenv('DB_MAX_CONNECTIONS', '20')),
            min_connections=int(os.getenv('DB_MIN_CONNECTIONS', '2'))
        )
    
    def _parse_connection_url(self, url: str) -> DatabaseConfig:
        """Parse PostgreSQL connection URL"""
        
        parsed = urlparse(url)
        
        return DatabaseConfig(
            host=parsed.hostname or 'localhost',
            port=parsed.port or 5432,
            database=parsed.path.lstrip('/') or 'bjj_scoring',
            username=parsed.username or 'postgres',
            password=parsed.password or '',
            ssl_mode='require' if parsed.scheme == 'postgresql+ssl' else 'prefer'
        )
    
    def _build_connection_string(self) -> str:
        """Build PostgreSQL connection string"""
        
        return (
            f"host={self.config.host} "
            f"port={self.config.port} "
            f"dbname={self.config.database} "
            f"user={self.config.username} "
            f"password={self.config.password} "
            f"sslmode={self.config.ssl_mode} "
            f"connect_timeout={self.config.connection_timeout}"
        )
    
    def _initialize_database(self):
        """Initialize database with required tables"""
        
        try:
            # First, ensure database exists
            self._ensure_database_exists()
            
            # Run migrations
            self._run_migrations()
            
            # Initialize connection pool
            self._initialize_connection_pool()
            
            self.logger.info("PostgreSQL database initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize PostgreSQL database: {e}")
            raise
    
    def _ensure_database_exists(self):
        """Ensure the target database exists"""
        
        try:
            # Connect to postgres database to create target database
            temp_config = self.config
            temp_config.database = 'postgres'
            temp_connection_string = (
                f"host={temp_config.host} "
                f"port={temp_config.port} "
                f"dbname=postgres "
                f"user={temp_config.username} "
                f"password={temp_config.password} "
                f"sslmode={temp_config.ssl_mode} "
                f"connect_timeout={temp_config.connection_timeout}"
            )
            
            conn = psycopg2.connect(temp_connection_string)
            conn.autocommit = True
            cursor = conn.cursor()
            
            # Check if database exists
            cursor.execute(
                "SELECT 1 FROM pg_catalog.pg_database WHERE datname = %s",
                (self.config.database,)
            )
            
            if not cursor.fetchone():
                # Create database
                cursor.execute(f'CREATE DATABASE "{self.config.database}"')
                self.logger.info(f"Created database: {self.config.database}")
            
            cursor.close()
            conn.close()
            
        except Exception as e:
            self.logger.warning(f"Could not ensure database exists: {e}")
    
    def _run_migrations(self):
        """Run database migrations"""
        
        migrations = [
            self._migration_001_initial_tables,
            self._migration_002_training_tables,
            self._migration_003_health_monitoring,
            self._migration_004_model_versioning,
            self._migration_005_analytics_tables
        ]
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Create migrations table if it doesn't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Get applied migrations
            cursor.execute('SELECT version FROM schema_migrations ORDER BY version')
            applied_migrations = {row[0] for row in cursor.fetchall()}
            
            # Apply pending migrations
            for i, migration in enumerate(migrations, 1):
                if i not in applied_migrations:
                    try:
                        self.logger.info(f"Running migration {i}")
                        migration(cursor)
                        
                        cursor.execute(
                            'INSERT INTO schema_migrations (version) VALUES (%s)',
                            (i,)
                        )
                        
                        conn.commit()
                        self.logger.info(f"Migration {i} completed")
                        
                    except Exception as e:
                        conn.rollback()
                        self.logger.error(f"Migration {i} failed: {e}")
                        raise
            
            cursor.close()
    
    def _migration_001_initial_tables(self, cursor):
        """Initial database tables migration"""
        
        # Matches table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS matches (
                id SERIAL PRIMARY KEY,
                title VARCHAR(255),
                fighter1_name VARCHAR(100),
                fighter2_name VARCHAR(100),
                tournament VARCHAR(100),
                division VARCHAR(50),
                weight_class VARCHAR(50),
                belt_level VARCHAR(20),
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                winner VARCHAR(20),
                victory_type VARCHAR(50),
                final_score JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Match events table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS match_events (
                id SERIAL PRIMARY KEY,
                match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
                timestamp TIMESTAMP,
                event_type VARCHAR(50),
                fighter VARCHAR(20),
                points INTEGER DEFAULT 0,
                advantages INTEGER DEFAULT 0,
                penalties INTEGER DEFAULT 0,
                gesture_type VARCHAR(50),
                confidence REAL,
                source VARCHAR(20) DEFAULT 'auto',
                verified BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Gestures table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detected_gestures (
                id SERIAL PRIMARY KEY,
                match_id INTEGER REFERENCES matches(id) ON DELETE CASCADE,
                timestamp TIMESTAMP,
                gesture_type VARCHAR(50),
                confidence REAL,
                bounding_box JSONB,
                image_data TEXT,
                verified BOOLEAN DEFAULT FALSE,
                human_label VARCHAR(50),
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_created_at ON matches(created_at)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_match_events_match_id ON match_events(match_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_match_events_timestamp ON match_events(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_gestures_match_id ON detected_gestures(match_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_gestures_verified ON detected_gestures(verified)')
    
    def _migration_002_training_tables(self, cursor):
        """Training data tables migration"""
        
        # Training data table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_data (
                id SERIAL PRIMARY KEY,
                image_data TEXT,
                gesture_type VARCHAR(50),
                confidence REAL DEFAULT 1.0,
                source VARCHAR(50) DEFAULT 'manual',
                verified BOOLEAN DEFAULT TRUE,
                user_label VARCHAR(50),
                video_title VARCHAR(255),
                video_id VARCHAR(100),
                frame_number INTEGER,
                timestamp_in_video REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Model training history
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_training_history (
                id SERIAL PRIMARY KEY,
                model_version VARCHAR(50),
                training_samples INTEGER,
                validation_accuracy REAL,
                training_time_minutes REAL,
                hyperparameters JSONB,
                training_data_hash VARCHAR(64),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_training_data_gesture_type ON training_data(gesture_type)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_training_data_verified ON training_data(verified)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_training_data_source ON training_data(source)')
    
    def _migration_003_health_monitoring(self, cursor):
        """Health monitoring tables migration"""
        
        # System metrics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_metrics (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP,
                cpu_percent REAL,
                memory_percent REAL,
                memory_used_mb REAL,
                memory_available_mb REAL,
                disk_percent REAL,
                disk_used_gb REAL,
                disk_free_gb REAL,
                gpu_percent REAL,
                gpu_memory_mb REAL,
                temperature_celsius REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Service status
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS service_status (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP,
                service_name VARCHAR(100),
                status VARCHAR(20),
                response_time_ms REAL,
                error_message TEXT,
                uptime_seconds REAL,
                version VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Application metrics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS app_metrics (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP,
                total_detections INTEGER,
                successful_detections INTEGER,
                failed_detections INTEGER,
                average_detection_time_ms REAL,
                active_websocket_connections INTEGER,
                database_connections INTEGER,
                model_accuracy REAL,
                model_version VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Alerts
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP,
                alert_type VARCHAR(100),
                severity VARCHAR(20),
                message TEXT,
                resolved BOOLEAN DEFAULT FALSE,
                resolved_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes for performance
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_system_metrics_timestamp ON system_metrics(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_service_status_service_name ON service_status(service_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_service_status_timestamp ON service_status(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_alerts_resolved ON alerts(resolved)')
    
    def _migration_004_model_versioning(self, cursor):
        """Model versioning tables migration"""
        
        # Model versions
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_versions (
                id SERIAL PRIMARY KEY,
                version VARCHAR(50) UNIQUE,
                model_path VARCHAR(255),
                weights_path VARCHAR(255),
                metadata_path VARCHAR(255),
                training_data_hash VARCHAR(64),
                validation_accuracy REAL,
                training_samples INTEGER,
                architecture_hash VARCHAR(64),
                parent_version VARCHAR(50),
                tags TEXT[],
                notes TEXT,
                is_active BOOLEAN DEFAULT FALSE,
                file_size_mb REAL,
                training_time_minutes REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Model validation results
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_validation_results (
                id SERIAL PRIMARY KEY,
                model_version VARCHAR(50) REFERENCES model_versions(version),
                accuracy REAL,
                precision_score REAL,
                recall REAL,
                f1_score REAL,
                confusion_matrix JSONB,
                per_class_metrics JSONB,
                total_samples INTEGER,
                validation_date TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_model_versions_active ON model_versions(is_active)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_model_versions_created_at ON model_versions(created_at)')
    
    def _migration_005_analytics_tables(self, cursor):
        """Analytics and reporting tables migration"""
        
        # Fighter profiles
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS fighter_profiles (
                id SERIAL PRIMARY KEY,
                name VARCHAR(100) UNIQUE,
                team VARCHAR(100),
                belt_rank VARCHAR(20),
                weight_class VARCHAR(50),
                total_matches INTEGER DEFAULT 0,
                wins INTEGER DEFAULT 0,
                losses INTEGER DEFAULT 0,
                submissions INTEGER DEFAULT 0,
                points_scored INTEGER DEFAULT 0,
                advantages_scored INTEGER DEFAULT 0,
                penalties_received INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Tournament analytics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tournament_analytics (
                id SERIAL PRIMARY KEY,
                tournament_name VARCHAR(100),
                date_held DATE,
                total_matches INTEGER,
                total_participants INTEGER,
                divisions JSONB,
                weight_classes JSONB,
                statistics JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Performance analytics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS performance_analytics (
                id SERIAL PRIMARY KEY,
                date DATE,
                total_detections INTEGER,
                detection_accuracy REAL,
                average_response_time_ms REAL,
                system_uptime_percentage REAL,
                error_rate REAL,
                peak_concurrent_users INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_fighter_profiles_name ON fighter_profiles(name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_tournament_analytics_date ON tournament_analytics(date_held)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_performance_analytics_date ON performance_analytics(date)')
    
    def _initialize_connection_pool(self):
        """Initialize connection pool with minimum connections"""
        
        with self.pool_lock:
            for _ in range(self.config.min_connections):
                try:
                    conn = psycopg2.connect(self.connection_string)
                    conn.autocommit = False
                    self.connection_pool.append(conn)
                    self.active_connections += 1
                except Exception as e:
                    self.logger.error(f"Failed to create initial connection: {e}")
    
    @contextmanager
    def get_connection(self):
        """Get a database connection from the pool"""
        
        conn = None
        try:
            # Get connection from pool
            with self.pool_lock:
                if self.connection_pool:
                    conn = self.connection_pool.pop()
                elif self.active_connections < self.config.max_connections:
                    conn = psycopg2.connect(self.connection_string)
                    conn.autocommit = False
                    self.active_connections += 1
                else:
                    # Wait for available connection
                    time.sleep(0.1)
                    if self.connection_pool:
                        conn = self.connection_pool.pop()
                    else:
                        raise Exception("No database connections available")
            
            # Test connection
            if conn.closed != 0:
                conn = psycopg2.connect(self.connection_string)
                conn.autocommit = False
            
            yield conn
            
        except Exception as e:
            if conn:
                conn.rollback()
            self.logger.error(f"Database connection error: {e}")
            raise
            
        finally:
            # Return connection to pool
            if conn and conn.closed == 0:
                with self.pool_lock:
                    if len(self.connection_pool) < self.config.max_connections:
                        self.connection_pool.append(conn)
                    else:
                        conn.close()
                        self.active_connections -= 1
    
    def test_connection(self) -> Dict:
        """Test database connectivity"""
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT version()')
                version = cursor.fetchone()[0]
                cursor.close()
                
                return {
                    'success': True,
                    'version': version,
                    'host': self.config.host,
                    'database': self.config.database,
                    'active_connections': self.active_connections,
                    'pool_size': len(self.connection_pool)
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'host': self.config.host,
                'database': self.config.database
            }
    
    def execute_query(self, query: str, params: tuple = None, fetch: str = 'all') -> Any:
        """Execute a query and return results"""
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
                cursor.execute(query, params)
                
                if fetch == 'one':
                    result = cursor.fetchone()
                elif fetch == 'all':
                    result = cursor.fetchall()
                elif fetch == 'none':
                    result = cursor.rowcount
                else:
                    result = cursor.fetchmany(fetch)
                
                conn.commit()
                cursor.close()
                
                return result
                
        except Exception as e:
            self.logger.error(f"Query execution error: {e}")
            raise
    
    def insert_match(self, match_data: Dict) -> int:
        """Insert a new match and return the ID"""
        
        query = '''
            INSERT INTO matches (
                title, fighter1_name, fighter2_name, tournament, 
                division, weight_class, belt_level, start_time
            ) VALUES (
                %(title)s, %(fighter1_name)s, %(fighter2_name)s, %(tournament)s,
                %(division)s, %(weight_class)s, %(belt_level)s, %(start_time)s
            ) RETURNING id
        '''
        
        result = self.execute_query(query, match_data, 'one')
        return result['id'] if result else None
    
    def insert_match_event(self, event_data: Dict) -> bool:
        """Insert a match event"""
        
        query = '''
            INSERT INTO match_events (
                match_id, timestamp, event_type, fighter, points, 
                advantages, penalties, gesture_type, confidence, source
            ) VALUES (
                %(match_id)s, %(timestamp)s, %(event_type)s, %(fighter)s, %(points)s,
                %(advantages)s, %(penalties)s, %(gesture_type)s, %(confidence)s, %(source)s
            )
        '''
        
        try:
            self.execute_query(query, event_data, 'none')
            return True
        except Exception as e:
            self.logger.error(f"Failed to insert match event: {e}")
            return False
    
    def insert_detected_gesture(self, gesture_data: Dict) -> bool:
        """Insert a detected gesture"""
        
        query = '''
            INSERT INTO detected_gestures (
                match_id, timestamp, gesture_type, confidence, 
                bounding_box, image_data, verified
            ) VALUES (
                %(match_id)s, %(timestamp)s, %(gesture_type)s, %(confidence)s,
                %(bounding_box)s, %(image_data)s, %(verified)s
            )
        '''
        
        try:
            self.execute_query(query, gesture_data, 'none')
            return True
        except Exception as e:
            self.logger.error(f"Failed to insert gesture: {e}")
            return False
    
    def get_recent_matches(self, limit: int = 10) -> List[Dict]:
        """Get recent matches"""
        
        query = '''
            SELECT * FROM matches 
            ORDER BY created_at DESC 
            LIMIT %s
        '''
        
        return self.execute_query(query, (limit,), 'all') or []
    
    def get_match_events(self, match_id: int) -> List[Dict]:
        """Get events for a specific match"""
        
        query = '''
            SELECT * FROM match_events 
            WHERE match_id = %s 
            ORDER BY timestamp
        '''
        
        return self.execute_query(query, (match_id,), 'all') or []
    
    def get_training_data(self, gesture_type: str = None, limit: int = 100) -> List[Dict]:
        """Get training data, optionally filtered by gesture type"""
        
        if gesture_type:
            query = '''
                SELECT * FROM training_data 
                WHERE gesture_type = %s AND verified = TRUE
                ORDER BY created_at DESC 
                LIMIT %s
            '''
            params = (gesture_type, limit)
        else:
            query = '''
                SELECT * FROM training_data 
                WHERE verified = TRUE
                ORDER BY created_at DESC 
                LIMIT %s
            '''
            params = (limit,)
        
        return self.execute_query(query, params, 'all') or []
    
    def insert_training_data(self, training_data: Dict) -> bool:
        """Insert training data"""
        
        query = '''
            INSERT INTO training_data (
                image_data, gesture_type, confidence, source, 
                verified, user_label, video_title, video_id
            ) VALUES (
                %(image_data)s, %(gesture_type)s, %(confidence)s, %(source)s,
                %(verified)s, %(user_label)s, %(video_title)s, %(video_id)s
            )
        '''
        
        try:
            self.execute_query(query, training_data, 'none')
            return True
        except Exception as e:
            self.logger.error(f"Failed to insert training data: {e}")
            return False
    
    def cleanup_old_data(self, days_to_keep: int = 30) -> Dict:
        """Clean up old data to prevent database bloat"""
        
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        cleanup_results = {}
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                # Clean up old system metrics
                cursor.execute(
                    'DELETE FROM system_metrics WHERE created_at < %s',
                    (cutoff_date,)
                )
                cleanup_results['system_metrics'] = cursor.rowcount
                
                # Clean up old service status
                cursor.execute(
                    'DELETE FROM service_status WHERE created_at < %s',
                    (cutoff_date,)
                )
                cleanup_results['service_status'] = cursor.rowcount
                
                # Clean up old app metrics
                cursor.execute(
                    'DELETE FROM app_metrics WHERE created_at < %s',
                    (cutoff_date,)
                )
                cleanup_results['app_metrics'] = cursor.rowcount
                
                # Clean up resolved alerts older than 90 days
                alert_cutoff = datetime.now() - timedelta(days=90)
                cursor.execute(
                    'DELETE FROM alerts WHERE resolved = TRUE AND created_at < %s',
                    (alert_cutoff,)
                )
                cleanup_results['alerts'] = cursor.rowcount
                
                conn.commit()
                cursor.close()
                
                self.logger.info(f"Database cleanup completed: {cleanup_results}")
                return cleanup_results
                
        except Exception as e:
            self.logger.error(f"Database cleanup failed: {e}")
            return {'error': str(e)}
    
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                stats = {}
                
                # Table sizes
                cursor.execute('''
                    SELECT 
                        schemaname as schema,
                        tablename as table_name,
                        pg_total_relation_size(schemaname||'.'||tablename) as size_bytes
                    FROM pg_tables 
                    WHERE schemaname = 'public'
                    ORDER BY size_bytes DESC
                ''')
                
                table_sizes = []
                total_size = 0
                for row in cursor.fetchall():
                    size_mb = row[2] / (1024 * 1024)
                    table_sizes.append({
                        'table': row[1],
                        'size_mb': round(size_mb, 2)
                    })
                    total_size += size_mb
                
                stats['table_sizes'] = table_sizes
                stats['total_size_mb'] = round(total_size, 2)
                
                # Row counts
                tables = ['matches', 'match_events', 'detected_gestures', 
                         'training_data', 'system_metrics', 'service_status']
                
                row_counts = {}
                for table in tables:
                    try:
                        cursor.execute(f'SELECT COUNT(*) FROM {table}')
                        count = cursor.fetchone()[0]
                        row_counts[table] = count
                    except:
                        row_counts[table] = 0
                
                stats['row_counts'] = row_counts
                
                # Connection info
                cursor.execute('SELECT COUNT(*) FROM pg_stat_activity')
                stats['total_connections'] = cursor.fetchone()[0]
                
                cursor.close()
                return stats
                
        except Exception as e:
            self.logger.error(f"Failed to get database stats: {e}")
            return {'error': str(e)}
    
    def _connection_monitor(self):
        """Background thread to monitor connection health"""
        
        while True:
            try:
                time.sleep(60)  # Check every minute
                
                # Test connections in pool
                with self.pool_lock:
                    healthy_connections = []
                    
                    for conn in self.connection_pool:
                        try:
                            if conn.closed == 0:
                                cursor = conn.cursor()
                                cursor.execute('SELECT 1')
                                cursor.close()
                                healthy_connections.append(conn)
                            else:
                                self.active_connections -= 1
                        except:
                            try:
                                conn.close()
                            except:
                                pass
                            self.active_connections -= 1
                    
                    self.connection_pool = healthy_connections
                    
                    # Maintain minimum connections
                    while (len(self.connection_pool) < self.config.min_connections and 
                           self.active_connections < self.config.max_connections):
                        try:
                            conn = psycopg2.connect(self.connection_string)
                            conn.autocommit = False
                            self.connection_pool.append(conn)
                            self.active_connections += 1
                        except:
                            break
                
            except Exception as e:
                self.logger.error(f"Connection monitor error: {e}")
    
    def close_all_connections(self):
        """Close all connections in the pool"""
        
        with self.pool_lock:
            for conn in self.connection_pool:
                try:
                    conn.close()
                except:
                    pass
            
            self.connection_pool.clear()
            self.active_connections = 0
        
        self.logger.info("All database connections closed")

# Global PostgreSQL database instance
# Try PostgreSQL first, fallback to SQLite if needed
try:
    postgresql_db = PostgreSQLDatabase()
    db = postgresql_db  # Use PostgreSQL as primary database
except Exception as e:
    logging.getLogger(__name__).warning(f"PostgreSQL not available, using SQLite fallback: {e}")
    from database_sqlite import db  # Fallback to SQLite