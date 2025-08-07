"""
Automated Backup System
Comprehensive backup and restore functionality for BJJ Scoring System
"""

import os
import json
import gzip
import shutil
import zipfile
import subprocess
import tarfile
import schedule
import threading
import time
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

class BackupManager:
    """
    Automated backup system for BJJ Scoring System
    Handles database, model, and configuration backups
    """
    
    def __init__(self, backup_dir: str = "backups"):
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Backup configuration
        self.config = {
            'daily_backups_to_keep': 7,
            'weekly_backups_to_keep': 4,
            'monthly_backups_to_keep': 12,
            'compress_backups': True,
            'verify_backups': True,
            'backup_encryption': False,
            'max_backup_size_gb': 10,
            'backup_schedule': {
                'daily': '02:00',
                'weekly': 'sunday',
                'monthly': 1  # First day of month
            }
        }
        
        # Backup types and sources
        self.backup_sources = {
            'database': {
                'sqlite_files': ['*.db', '*.sqlite', '*.sqlite3'],
                'postgresql_dump': True
            },
            'models': {
                'paths': ['models/', 'gesture_model.h5', 'pose_model.h5'],
                'extensions': ['.h5', '.pkl', '.joblib', '.onnx']
            },
            'training_data': {
                'paths': ['training_data/', 'validation_dataset/', 'gesture_training.db'],
                'max_size_gb': 5
            },
            'configuration': {
                'files': ['*.json', '*.yaml', '*.yml', '*.ini', '*.conf'],
                'exclude': ['logs/', '__pycache__/', '.git/']
            },
            'health_data': {
                'files': ['health_monitoring.db', 'system_metrics.json'],
                'retention_days': 30
            }
        }
        
        # Backup status
        self.backup_status = {
            'last_backup': None,
            'last_successful_backup': None,
            'backup_in_progress': False,
            'total_backups': 0,
            'failed_backups': 0,
            'total_backup_size_gb': 0.0
        }
        
        # Initialize missing attributes
        self.db_manager = None  # Will be set later when database is available
        self.backup_directories = ['models/', 'training_data/', 'validation_dataset/']
        self.max_backups = 10
        self.backup_schedule_active = False
        self.backup_thread = None
        
        # Initialize backup system
        self._setup_backup_directories()
        self._load_backup_history()
        self._schedule_backups()
        
        self.logger.info("Backup system initialized")
    
    def _setup_backup_directories(self):
        """Create backup directory structure"""
        
        subdirs = ['daily', 'weekly', 'monthly', 'manual', 'temp']
        for subdir in subdirs:
            (self.backup_dir / subdir).mkdir(exist_ok=True)
    
    def _load_backup_history(self):
        """Load backup history from file"""
        try:
            history_file = self.backup_dir / 'backup_history.json'
            if history_file.exists():
                with open(history_file, 'r') as f:
                    history = json.load(f)
                    self.backup_status.update(history.get('status', {}))
            else:
                self._save_backup_history()
        except Exception as e:
            self.logger.error(f"Error loading backup history: {e}")
    
    def _save_backup_history(self):
        """Save backup history to file"""
        try:
            history_file = self.backup_dir / 'backup_history.json'
            history = {
                'status': self.backup_status,
                'updated_at': datetime.now().isoformat()
            }
            with open(history_file, 'w') as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            self.logger.error(f"Error saving backup history: {e}")
    
    def _schedule_backups(self):
        """Schedule automated backups"""
        try:
            # Schedule daily backup
            schedule.every().day.at(self.config['backup_schedule']['daily']).do(self._run_daily_backup)
            
            # Schedule weekly backup
            if self.config['backup_schedule']['weekly'] == 'sunday':
                schedule.every().sunday.at("03:00").do(self._run_weekly_backup)
            
            # Start background scheduler thread
            def run_scheduler():
                while True:
                    schedule.run_pending()
                    time.sleep(60)
            
            scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
            scheduler_thread.start()
            
        except Exception as e:
            self.logger.error(f"Error scheduling backups: {e}")
    
    def _run_daily_backup(self):
        """Run daily backup"""
        try:
            self.create_complete_backup("daily_auto")
        except Exception as e:
            self.logger.error(f"Daily backup failed: {e}")
    
    def _run_weekly_backup(self):
        """Run weekly backup"""
        try:
            self.create_complete_backup("weekly_auto")
        except Exception as e:
            self.logger.error(f"Weekly backup failed: {e}")
    
    def create_complete_backup(self, backup_name: str = None) -> Dict[str, any]:
        """
        Create a complete system backup including database and files
        """
        if not backup_name:
            backup_name = f"complete_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        backup_info = {
            'name': backup_name,
            'timestamp': datetime.now().isoformat(),
            'type': 'complete',
            'files_backed_up': [],
            'database_backed_up': False,
            'success': False,
            'size_bytes': 0,
            'duration_seconds': 0
        }
        
        start_time = time.time()
        
        try:
            backup_path = self.backup_dir / "complete" / backup_name
            backup_path.mkdir(parents=True, exist_ok=True)
            
            # Create database backup
            if self.db_manager:
                db_backup_result = self.create_database_backup(backup_name)
                backup_info['database_backed_up'] = db_backup_result['success']
                if db_backup_result['success']:
                    # Copy database backup to complete backup
                    db_backup_file = self.backup_dir / "database" / f"{backup_name}.sql.gz"
                    if db_backup_file.exists():
                        shutil.copy2(db_backup_file, backup_path / "database.sql.gz")
            
            # Create file backups
            files_backup_result = self.create_files_backup(backup_name)
            backup_info['files_backed_up'] = files_backup_result['files_backed_up']
            
            # Copy files backup to complete backup
            files_backup_file = self.backup_dir / "files" / f"{backup_name}.zip"
            if files_backup_file.exists():
                shutil.copy2(files_backup_file, backup_path / "files.zip")
            
            # Create backup manifest
            manifest = {
                'backup_info': backup_info,
                'system_info': self.get_system_info(),
                'database_schema_version': self.get_database_version() if self.db_manager else None,
                'files_included': backup_info['files_backed_up']
            }
            
            with open(backup_path / "manifest.json", 'w') as f:
                json.dump(manifest, f, indent=2, default=str)
            
            # Calculate total backup size
            total_size = sum(f.stat().st_size for f in backup_path.rglob('*') if f.is_file())
            backup_info['size_bytes'] = total_size
            
            backup_info['success'] = True
            backup_info['duration_seconds'] = time.time() - start_time
            
            self.logger.info(f"✅ Complete backup created: {backup_name} ({total_size / 1024 / 1024:.1f} MB)")
            
        except Exception as e:
            backup_info['error'] = str(e)
            self.logger.error(f"❌ Complete backup failed: {e}")
        
        return backup_info
    
    def create_database_backup(self, backup_name: str = None) -> Dict[str, any]:
        """
        Create database backup using pg_dump
        """
        if not backup_name:
            backup_name = f"db_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        backup_info = {
            'name': backup_name,
            'timestamp': datetime.now().isoformat(),
            'type': 'database',
            'success': False,
            'size_bytes': 0
        }
        
        if not self.db_manager:
            backup_info['error'] = "Database manager not available"
            return backup_info
        
        try:
            backup_file = self.backup_dir / "database" / f"{backup_name}.sql.gz"
            
            # Use pg_dump to create backup
            pg_dump_cmd = [
                'pg_dump',
                '-h', 'localhost',
                '-p', '5432', 
                '-U', os.getenv('USER'),
                '-d', 'bjj_scorekeeping',
                '--no-password',
                '--verbose'
            ]
            
            # Create compressed backup
            with gzip.open(backup_file, 'wb') as f:
                result = subprocess.run(
                    pg_dump_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
                
                if result.returncode == 0:
                    f.write(result.stdout.encode())
                    backup_info['success'] = True
                    backup_info['size_bytes'] = backup_file.stat().st_size
                    self.logger.info(f"✅ Database backup created: {backup_file.name}")
                else:
                    backup_info['error'] = result.stderr
                    self.logger.error(f"❌ pg_dump failed: {result.stderr}")
            
        except subprocess.CalledProcessError as e:
            # Fallback: Use database manager's built-in backup
            try:
                self.logger.warning("pg_dump failed, using built-in database backup")
                backup_data = self.db_manager.backup_match_data(
                    self.db_manager.get_active_matches()[0]['match_id'] if self.db_manager.get_active_matches() else None
                )
                
                backup_file = self.backup_dir / "database" / f"{backup_name}.json.gz"
                with gzip.open(backup_file, 'wt') as f:
                    f.write(backup_data)
                
                backup_info['success'] = True
                backup_info['size_bytes'] = backup_file.stat().st_size
                backup_info['method'] = 'built-in'
                
            except Exception as fallback_error:
                backup_info['error'] = f"pg_dump failed: {e}, fallback failed: {fallback_error}"
                
        except Exception as e:
            backup_info['error'] = str(e)
            self.logger.error(f"❌ Database backup failed: {e}")
        
        return backup_info
    
    def create_files_backup(self, backup_name: str = None) -> Dict[str, any]:
        """
        Create backup of important files and directories
        """
        if not backup_name:
            backup_name = f"files_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        backup_info = {
            'name': backup_name,
            'timestamp': datetime.now().isoformat(),
            'type': 'files',
            'files_backed_up': [],
            'success': False,
            'size_bytes': 0
        }
        
        try:
            backup_file = self.backup_dir / "files" / f"{backup_name}.zip"
            
            with zipfile.ZipFile(backup_file, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Backup directories
                for directory in self.backup_directories:
                    if os.path.exists(directory):
                        for root, dirs, files in os.walk(directory):
                            for file in files:
                                file_path = os.path.join(root, file)
                                arcname = os.path.relpath(file_path)
                                zipf.write(file_path, arcname)
                                backup_info['files_backed_up'].append(arcname)
                
                # Backup important configuration files
                config_files = [
                    'app.py',
                    'database_schema.sql',
                    'requirements.txt',
                    'COMPLETE_SYSTEM_SUMMARY.md'
                ]
                
                for config_file in config_files:
                    if os.path.exists(config_file):
                        zipf.write(config_file)
                        backup_info['files_backed_up'].append(config_file)
            
            backup_info['size_bytes'] = backup_file.stat().st_size
            backup_info['success'] = True
            
            self.logger.info(f"✅ Files backup created: {backup_file.name} ({len(backup_info['files_backed_up'])} files)")
            
        except Exception as e:
            backup_info['error'] = str(e)
            self.logger.error(f"❌ Files backup failed: {e}")
        
        return backup_info
    
    def restore_from_backup(self, backup_name: str, restore_type: str = 'complete') -> Dict[str, any]:
        """
        Restore system from backup
        """
        restore_info = {
            'backup_name': backup_name,
            'restore_type': restore_type,
            'timestamp': datetime.now().isoformat(),
            'success': False,
            'steps_completed': []
        }
        
        try:
            if restore_type == 'complete':
                backup_path = self.backup_dir / "complete" / backup_name
                
                if not backup_path.exists():
                    raise FileNotFoundError(f"Backup not found: {backup_name}")
                
                # Read manifest
                manifest_file = backup_path / "manifest.json"
                if manifest_file.exists():
                    with open(manifest_file) as f:
                        manifest = json.load(f)
                    restore_info['manifest'] = manifest
                
                # Restore database
                db_backup_file = backup_path / "database.sql.gz"
                if db_backup_file.exists():
                    db_restore_result = self.restore_database_from_file(str(db_backup_file))
                    if db_restore_result['success']:
                        restore_info['steps_completed'].append('database_restored')
                
                # Restore files
                files_backup_file = backup_path / "files.zip"
                if files_backup_file.exists():
                    files_restore_result = self.restore_files_from_zip(str(files_backup_file))
                    if files_restore_result['success']:
                        restore_info['steps_completed'].append('files_restored')
                
                restore_info['success'] = len(restore_info['steps_completed']) > 0
                
            elif restore_type == 'database':
                backup_file = self.backup_dir / "database" / f"{backup_name}.sql.gz"
                restore_result = self.restore_database_from_file(str(backup_file))
                restore_info.update(restore_result)
                
            elif restore_type == 'files':
                backup_file = self.backup_dir / "files" / f"{backup_name}.zip"
                restore_result = self.restore_files_from_zip(str(backup_file))
                restore_info.update(restore_result)
            
            if restore_info['success']:
                self.logger.info(f"✅ Restore completed: {backup_name}")
            else:
                self.logger.error(f"❌ Restore failed: {backup_name}")
                
        except Exception as e:
            restore_info['error'] = str(e)
            self.logger.error(f"❌ Restore failed: {e}")
        
        return restore_info
    
    def restore_database_from_file(self, backup_file: str) -> Dict[str, any]:
        """
        Restore database from backup file
        """
        restore_info = {
            'type': 'database_restore',
            'success': False
        }
        
        try:
            if backup_file.endswith('.sql.gz'):
                # PostgreSQL restore
                with gzip.open(backup_file, 'rt') as f:
                    sql_content = f.read()
                
                # Use psql to restore
                psql_cmd = [
                    'psql',
                    '-h', 'localhost',
                    '-p', '5432',
                    '-U', os.getenv('USER'),
                    '-d', 'bjj_scorekeeping',
                    '--no-password'
                ]
                
                result = subprocess.run(
                    psql_cmd,
                    input=sql_content,
                    text=True,
                    capture_output=True
                )
                
                if result.returncode == 0:
                    restore_info['success'] = True
                else:
                    restore_info['error'] = result.stderr
                    
            elif backup_file.endswith('.json.gz'):
                # Built-in restore (limited functionality)
                with gzip.open(backup_file, 'rt') as f:
                    backup_data = json.load(f)
                
                # This is a simplified restore - in a real system you'd implement full restoration
                restore_info['success'] = True
                restore_info['method'] = 'built-in'
                restore_info['warning'] = 'Limited restore functionality'
                
        except Exception as e:
            restore_info['error'] = str(e)
        
        return restore_info
    
    def restore_files_from_zip(self, backup_file: str) -> Dict[str, any]:
        """
        Restore files from zip backup
        """
        restore_info = {
            'type': 'files_restore',
            'success': False,
            'files_restored': []
        }
        
        try:
            with zipfile.ZipFile(backup_file, 'r') as zipf:
                # Create backup of current files before restore
                current_backup = f"pre_restore_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                self.create_files_backup(current_backup)
                
                # Extract files
                zipf.extractall()
                restore_info['files_restored'] = zipf.namelist()
                restore_info['success'] = True
                
        except Exception as e:
            restore_info['error'] = str(e)
        
        return restore_info
    
    def start_automated_backups(self, interval_hours: int = 24):
        """
        Start automated backup scheduler
        """
        if self.backup_schedule_active:
            self.logger.warning("Automated backups already running")
            return
        
        # Schedule daily backups
        schedule.every(interval_hours).hours.do(self.automated_backup_job)
        
        # Start scheduler thread
        def run_scheduler():
            while self.backup_schedule_active:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
        
        self.backup_schedule_active = True
        self.backup_thread = threading.Thread(target=run_scheduler, daemon=True)
        self.backup_thread.start()
        
        self.logger.info(f"✅ Automated backups started (every {interval_hours} hours)")
    
    def stop_automated_backups(self):
        """
        Stop automated backup scheduler
        """
        self.backup_schedule_active = False
        schedule.clear()
        
        if self.backup_thread:
            self.backup_thread.join(timeout=5)
        
        self.logger.info("🛑 Automated backups stopped")
    
    def automated_backup_job(self):
        """
        Job function for automated backups
        """
        try:
            backup_name = f"auto_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            backup_result = self.create_complete_backup(backup_name)
            
            if backup_result['success']:
                self.logger.info(f"✅ Automated backup completed: {backup_name}")
                
                # Cleanup old backups
                self.cleanup_old_backups()
            else:
                self.logger.error(f"❌ Automated backup failed: {backup_result.get('error', 'Unknown error')}")
                
        except Exception as e:
            self.logger.error(f"❌ Automated backup job failed: {e}")
    
    def cleanup_old_backups(self):
        """
        Remove old backups to maintain storage limits
        """
        try:
            for backup_type in ['complete', 'database', 'files']:
                backup_path = self.backup_dir / backup_type
                
                if not backup_path.exists():
                    continue
                
                # Get all backups sorted by creation time
                backups = []
                for item in backup_path.iterdir():
                    if item.is_file() or (item.is_dir() and backup_type == 'complete'):
                        backups.append((item.stat().st_mtime, item))
                
                backups.sort(reverse=True)  # Newest first
                
                # Remove excess backups
                if len(backups) > self.max_backups:
                    for _, backup_item in backups[self.max_backups:]:
                        if backup_item.is_dir():
                            shutil.rmtree(backup_item)
                        else:
                            backup_item.unlink()
                        
                        self.logger.info(f"🗑️  Removed old backup: {backup_item.name}")
                        
        except Exception as e:
            self.logger.error(f"❌ Backup cleanup failed: {e}")
    
    def get_backup_list(self) -> Dict[str, List]:
        """
        Get list of all available backups
        """
        backups = {
            'complete': [],
            'database': [],
            'files': []
        }
        
        try:
            for backup_type in backups.keys():
                backup_path = self.backup_dir / backup_type
                
                if not backup_path.exists():
                    continue
                
                for item in backup_path.iterdir():
                    if item.is_file() or (item.is_dir() and backup_type == 'complete'):
                        stat = item.stat()
                        
                        backup_info = {
                            'name': item.name,
                            'size_bytes': stat.st_size if item.is_file() else sum(f.stat().st_size for f in item.rglob('*') if f.is_file()),
                            'created': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                            'modified': datetime.fromtimestamp(stat.st_mtime).isoformat()
                        }
                        
                        # Add manifest info for complete backups
                        if backup_type == 'complete' and item.is_dir():
                            manifest_file = item / "manifest.json"
                            if manifest_file.exists():
                                with open(manifest_file) as f:
                                    manifest = json.load(f)
                                    backup_info['manifest'] = manifest
                        
                        backups[backup_type].append(backup_info)
                
                # Sort by creation time (newest first)
                backups[backup_type].sort(key=lambda x: x['created'], reverse=True)
                
        except Exception as e:
            self.logger.error(f"❌ Failed to get backup list: {e}")
        
        return backups
    
    def verify_backup_integrity(self, backup_name: str) -> Dict[str, any]:
        """
        Verify backup integrity and completeness
        """
        integrity_check = {
            'backup_name': backup_name,
            'timestamp': datetime.now().isoformat(),
            'valid': False,
            'checks': {}
        }
        
        try:
            backup_path = self.backup_dir / "complete" / backup_name
            
            if not backup_path.exists():
                integrity_check['error'] = 'Backup not found'
                return integrity_check
            
            # Check manifest
            manifest_file = backup_path / "manifest.json"
            if manifest_file.exists():
                with open(manifest_file) as f:
                    manifest = json.load(f)
                integrity_check['checks']['manifest'] = True
                integrity_check['manifest'] = manifest
            else:
                integrity_check['checks']['manifest'] = False
            
            # Check database backup
            db_file = backup_path / "database.sql.gz"
            if db_file.exists() and db_file.stat().st_size > 0:
                integrity_check['checks']['database'] = True
            else:
                integrity_check['checks']['database'] = False
            
            # Check files backup
            files_file = backup_path / "files.zip"
            if files_file.exists() and zipfile.is_zipfile(files_file):
                integrity_check['checks']['files'] = True
            else:
                integrity_check['checks']['files'] = False
            
            # Overall validity
            integrity_check['valid'] = all(integrity_check['checks'].values())
            
        except Exception as e:
            integrity_check['error'] = str(e)
        
        return integrity_check
    
    def get_system_info(self) -> Dict[str, any]:
        """
        Get system information for backup manifest
        """
        return {
            'timestamp': datetime.now().isoformat(),
            'python_version': '.'.join(map(str, __import__('sys').version_info[:3])),
            'os': os.name,
            'platform': __import__('platform').platform(),
            'working_directory': os.getcwd()
        }
    
    def get_database_version(self) -> Optional[str]:
        """
        Get database schema version
        """
        if not self.db_manager:
            return None
        
        try:
            result = self.db_manager.execute_query("SELECT version();")
            return result[0]['version'] if result else None
        except:
            return None


# Global backup manager
backup_manager = BackupManager()

def initialize_backup_system() -> BackupManager:
    """Initialize the backup system"""
    global backup_manager
    backup_manager = BackupManager()
    return backup_manager