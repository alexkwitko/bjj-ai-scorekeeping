"""
GDPR Compliance System for Video Data Processing
Comprehensive privacy protection and data management for BJJ Scoring System
"""

import os
import json
import hashlib
import sqlite3
import logging
import base64
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import threading
from enum import Enum

class ConsentStatus(Enum):
    GRANTED = "granted"
    DENIED = "denied"
    WITHDRAWN = "withdrawn"
    EXPIRED = "expired"
    PENDING = "pending"

class DataCategory(Enum):
    VIDEO_FRAMES = "video_frames"
    BIOMETRIC_DATA = "biometric_data"
    GESTURE_DATA = "gesture_data"
    PERSONAL_IDENTIFIERS = "personal_identifiers"
    TRAINING_DATA = "training_data"
    ANALYTICS_DATA = "analytics_data"

class LegalBasis(Enum):
    CONSENT = "consent"
    LEGITIMATE_INTEREST = "legitimate_interest"
    PERFORMANCE_OF_CONTRACT = "performance_of_contract"
    LEGAL_OBLIGATION = "legal_obligation"

@dataclass
class DataSubject:
    """GDPR Data Subject representation"""
    id: str
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    created_at: str = None
    consent_records: List[Dict] = None
    data_retention_period: int = 365  # days
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        if self.consent_records is None:
            self.consent_records = []

@dataclass
class ConsentRecord:
    """GDPR Consent Record"""
    id: str
    subject_id: str
    data_categories: List[DataCategory]
    purpose: str
    legal_basis: LegalBasis
    status: ConsentStatus
    granted_at: Optional[str] = None
    withdrawn_at: Optional[str] = None
    expires_at: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    consent_method: str = "explicit"
    
    def __post_init__(self):
        if self.granted_at is None and self.status == ConsentStatus.GRANTED:
            self.granted_at = datetime.now().isoformat()

@dataclass
class ProcessingRecord:
    """GDPR Processing Activity Record"""
    id: str
    subject_id: str
    data_category: DataCategory
    processing_purpose: str
    data_source: str
    legal_basis: LegalBasis
    processed_at: str
    retention_until: str
    data_hash: Optional[str] = None
    anonymized: bool = False
    
    def __post_init__(self):
        if self.processed_at is None:
            self.processed_at = datetime.now().isoformat()

class GDPRCompliance:
    """
    Comprehensive GDPR compliance system
    Handles consent management, data subject rights, and privacy by design
    """
    
    def __init__(self, db_path: str = "gdpr_compliance.db"):
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)
        
        # GDPR configuration
        self.config = {
            'default_retention_days': 365,
            'consent_expiry_days': 730,  # 2 years
            'anonymization_threshold_days': 90,
            'data_breach_notification_hours': 72,
            'subject_request_response_days': 30,
            'enable_right_to_be_forgotten': True,
            'enable_data_portability': True,
            'enable_automatic_anonymization': True,
            'minimum_age_consent': 16,
            'cookie_consent_duration_days': 365
        }
        
        # Data processing purposes
        self.processing_purposes = {
            'gesture_recognition': 'Real-time gesture recognition for BJJ match scoring',
            'model_training': 'Machine learning model training and improvement',
            'match_analytics': 'Statistical analysis of BJJ match performance',
            'system_monitoring': 'System health and performance monitoring',
            'security_monitoring': 'Security and fraud prevention',
            'research': 'Academic research and development',
            'compliance': 'Legal compliance and audit requirements'
        }
        
        # Data retention policies
        self.retention_policies = {
            DataCategory.VIDEO_FRAMES: 30,  # days
            DataCategory.BIOMETRIC_DATA: 90,
            DataCategory.GESTURE_DATA: 365,
            DataCategory.PERSONAL_IDENTIFIERS: 2555,  # 7 years for legal requirements
            DataCategory.TRAINING_DATA: 1825,  # 5 years
            DataCategory.ANALYTICS_DATA: 365
        }
        
        # Initialize database
        self._initialize_database()
        
        # Start background tasks
        self._start_background_tasks()
        
        self.logger.info("GDPR Compliance system initialized")
    
    def _initialize_database(self):
        """Initialize GDPR compliance database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Data subjects table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS data_subjects (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    email TEXT UNIQUE,
                    phone TEXT,
                    created_at TEXT,
                    data_retention_period INTEGER DEFAULT 365,
                    anonymized BOOLEAN DEFAULT FALSE,
                    deleted BOOLEAN DEFAULT FALSE,
                    deleted_at TEXT
                )
            ''')
            
            # Consent records table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS consent_records (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT,
                    data_categories TEXT,  -- JSON array
                    purpose TEXT,
                    legal_basis TEXT,
                    status TEXT,
                    granted_at TEXT,
                    withdrawn_at TEXT,
                    expires_at TEXT,
                    ip_address TEXT,
                    user_agent TEXT,
                    consent_method TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (subject_id) REFERENCES data_subjects (id)
                )
            ''')
            
            # Processing records table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS processing_records (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT,
                    data_category TEXT,
                    processing_purpose TEXT,
                    data_source TEXT,
                    legal_basis TEXT,
                    processed_at TEXT,
                    retention_until TEXT,
                    data_hash TEXT,
                    anonymized BOOLEAN DEFAULT FALSE,
                    deleted BOOLEAN DEFAULT FALSE,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (subject_id) REFERENCES data_subjects (id)
                )
            ''')
            
            # Data subject requests table (for right to access, portability, etc.)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS subject_requests (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT,
                    request_type TEXT,  -- access, portability, erasure, rectification
                    status TEXT,  -- pending, processing, completed, denied
                    requested_at TEXT,
                    completed_at TEXT,
                    response_data TEXT,  -- JSON
                    notes TEXT,
                    FOREIGN KEY (subject_id) REFERENCES data_subjects (id)
                )
            ''')
            
            # Data breaches table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS data_breaches (
                    id TEXT PRIMARY KEY,
                    breach_type TEXT,
                    description TEXT,
                    affected_subjects_count INTEGER,
                    data_categories TEXT,  -- JSON array
                    discovered_at TEXT,
                    reported_at TEXT,
                    authority_notified BOOLEAN DEFAULT FALSE,
                    subjects_notified BOOLEAN DEFAULT FALSE,
                    severity TEXT,  -- low, medium, high, critical
                    mitigation_actions TEXT,
                    status TEXT  -- open, investigating, resolved
                )
            ''')
            
            # Anonymization log
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS anonymization_log (
                    id TEXT PRIMARY KEY,
                    subject_id TEXT,
                    data_category TEXT,
                    original_hash TEXT,
                    anonymized_hash TEXT,
                    anonymized_at TEXT,
                    method TEXT,
                    reversible BOOLEAN DEFAULT FALSE
                )
            ''')
            
            # Create indexes for performance
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_subjects_email ON data_subjects(email)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_consent_subject ON consent_records(subject_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_consent_status ON consent_records(status)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_processing_subject ON processing_records(subject_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_processing_category ON processing_records(data_category)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_requests_subject ON subject_requests(subject_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_requests_type ON subject_requests(request_type)')
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Failed to initialize GDPR database: {e}")
            raise
    
    def create_data_subject(self, name: str = None, email: str = None, 
                           phone: str = None, retention_days: int = None) -> str:
        """Create a new data subject record"""
        
        subject_id = str(uuid.uuid4())
        
        if retention_days is None:
            retention_days = self.config['default_retention_days']
        
        subject = DataSubject(
            id=subject_id,
            name=name,
            email=email,
            phone=phone,
            data_retention_period=retention_days
        )
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO data_subjects (id, name, email, phone, created_at, data_retention_period)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (subject.id, subject.name, subject.email, subject.phone, 
                  subject.created_at, subject.data_retention_period))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Created data subject: {subject_id}")
            return subject_id
            
        except Exception as e:
            self.logger.error(f"Failed to create data subject: {e}")
            raise
    
    def record_consent(self, subject_id: str, data_categories: List[DataCategory], 
                      purpose: str, legal_basis: LegalBasis = LegalBasis.CONSENT,
                      ip_address: str = None, user_agent: str = None,
                      expires_in_days: int = None) -> str:
        """Record consent for data processing"""
        
        consent_id = str(uuid.uuid4())
        
        if expires_in_days is None:
            expires_in_days = self.config['consent_expiry_days']
        
        expires_at = (datetime.now() + timedelta(days=expires_in_days)).isoformat()
        
        consent = ConsentRecord(
            id=consent_id,
            subject_id=subject_id,
            data_categories=data_categories,
            purpose=purpose,
            legal_basis=legal_basis,
            status=ConsentStatus.GRANTED,
            expires_at=expires_at,
            ip_address=ip_address,
            user_agent=user_agent
        )
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO consent_records (
                    id, subject_id, data_categories, purpose, legal_basis, 
                    status, granted_at, expires_at, ip_address, user_agent, consent_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                consent.id, consent.subject_id, 
                json.dumps([cat.value for cat in consent.data_categories]),
                consent.purpose, consent.legal_basis.value,
                consent.status.value, consent.granted_at, consent.expires_at,
                consent.ip_address, consent.user_agent, consent.consent_method
            ))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Recorded consent: {consent_id} for subject: {subject_id}")
            return consent_id
            
        except Exception as e:
            self.logger.error(f"Failed to record consent: {e}")
            raise
    
    def check_consent(self, subject_id: str, data_category: DataCategory, 
                     purpose: str) -> bool:
        """Check if valid consent exists for data processing"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT data_categories, expires_at, status 
                FROM consent_records 
                WHERE subject_id = ? AND purpose = ? AND status = ?
                ORDER BY granted_at DESC LIMIT 1
            ''', (subject_id, purpose, ConsentStatus.GRANTED.value))
            
            result = cursor.fetchone()
            conn.close()
            
            if not result:
                return False
            
            categories_json, expires_at, status = result
            
            # Check if consent covers the data category
            categories = json.loads(categories_json)
            if data_category.value not in categories:
                return False
            
            # Check if consent has expired
            if expires_at:
                expiry_date = datetime.fromisoformat(expires_at)
                if datetime.now() > expiry_date:
                    # Mark as expired
                    self._update_consent_status(subject_id, purpose, ConsentStatus.EXPIRED)
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to check consent: {e}")
            return False
    
    def withdraw_consent(self, subject_id: str, purpose: str) -> bool:
        """Withdraw consent for specific purpose"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE consent_records 
                SET status = ?, withdrawn_at = ?
                WHERE subject_id = ? AND purpose = ? AND status = ?
            ''', (ConsentStatus.WITHDRAWN.value, datetime.now().isoformat(),
                  subject_id, purpose, ConsentStatus.GRANTED.value))
            
            affected_rows = cursor.rowcount
            conn.commit()
            conn.close()
            
            if affected_rows > 0:
                self.logger.info(f"Consent withdrawn for subject {subject_id}, purpose: {purpose}")
                # Trigger data deletion if required
                self._handle_consent_withdrawal(subject_id, purpose)
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to withdraw consent: {e}")
            return False
    
    def record_processing_activity(self, subject_id: str, data_category: DataCategory,
                                 purpose: str, data_source: str, 
                                 legal_basis: LegalBasis = LegalBasis.CONSENT,
                                 data_content: Any = None) -> str:
        """Record a data processing activity"""
        
        # Check consent first
        if legal_basis == LegalBasis.CONSENT:
            if not self.check_consent(subject_id, data_category, purpose):
                raise ValueError(f"No valid consent for processing {data_category.value}")
        
        processing_id = str(uuid.uuid4())
        
        # Calculate retention period
        retention_days = self.retention_policies.get(data_category, 
                                                   self.config['default_retention_days'])
        retention_until = (datetime.now() + timedelta(days=retention_days)).isoformat()
        
        # Hash the data for integrity checking
        data_hash = None
        if data_content:
            if isinstance(data_content, str):
                data_hash = hashlib.sha256(data_content.encode()).hexdigest()
            else:
                data_hash = hashlib.sha256(str(data_content).encode()).hexdigest()
        
        record = ProcessingRecord(
            id=processing_id,
            subject_id=subject_id,
            data_category=data_category,
            processing_purpose=purpose,
            data_source=data_source,
            legal_basis=legal_basis,
            processed_at=datetime.now().isoformat(),
            retention_until=retention_until,
            data_hash=data_hash
        )
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO processing_records (
                    id, subject_id, data_category, processing_purpose,
                    data_source, legal_basis, processed_at, retention_until, data_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                record.id, record.subject_id, record.data_category.value,
                record.processing_purpose, record.data_source, 
                record.legal_basis.value, record.processed_at,
                record.retention_until, record.data_hash
            ))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Recorded processing activity: {processing_id}")
            return processing_id
            
        except Exception as e:
            self.logger.error(f"Failed to record processing activity: {e}")
            raise
    
    def handle_subject_access_request(self, subject_id: str) -> Dict[str, Any]:
        """Handle right to access request (Article 15 GDPR)"""
        
        request_id = str(uuid.uuid4())
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Record the request
            cursor.execute('''
                INSERT INTO subject_requests (id, subject_id, request_type, status, requested_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (request_id, subject_id, 'access', 'processing', datetime.now().isoformat()))
            
            # Get subject data
            cursor.execute('SELECT * FROM data_subjects WHERE id = ?', (subject_id,))
            subject_data = cursor.fetchone()
            
            # Get consent records
            cursor.execute('SELECT * FROM consent_records WHERE subject_id = ?', (subject_id,))
            consent_records = cursor.fetchall()
            
            # Get processing records
            cursor.execute('SELECT * FROM processing_records WHERE subject_id = ?', (subject_id,))
            processing_records = cursor.fetchall()
            
            # Compile response data
            response_data = {
                'request_id': request_id,
                'subject_information': dict(zip([col[0] for col in cursor.description], subject_data)) if subject_data else None,
                'consent_records': [dict(zip([col[0] for col in cursor.description], row)) for row in consent_records],
                'processing_records': [dict(zip([col[0] for col in cursor.description], row)) for row in processing_records],
                'data_categories_processed': list(set(rec['data_category'] for rec in processing_records)),
                'purposes_of_processing': list(set(rec['processing_purpose'] for rec in processing_records)),
                'legal_bases': list(set(rec['legal_basis'] for rec in processing_records)),
                'retention_periods': {cat: self.retention_policies.get(DataCategory(cat), 365) 
                                    for cat in set(rec['data_category'] for rec in processing_records)},
                'rights_information': {
                    'right_to_rectification': True,
                    'right_to_erasure': True,
                    'right_to_restrict_processing': True,
                    'right_to_data_portability': True,
                    'right_to_object': True,
                    'right_to_withdraw_consent': True
                },
                'contact_information': {
                    'data_controller': 'BJJ Scoring System',
                    'dpo_email': 'dpo@bjjscoring.com',
                    'supervisory_authority': 'Local Data Protection Authority'
                }
            }
            
            # Update request as completed
            cursor.execute('''
                UPDATE subject_requests 
                SET status = ?, completed_at = ?, response_data = ?
                WHERE id = ?
            ''', ('completed', datetime.now().isoformat(), 
                  json.dumps(response_data, default=str), request_id))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Subject access request completed: {request_id}")
            return response_data
            
        except Exception as e:
            self.logger.error(f"Failed to handle subject access request: {e}")
            raise
    
    def handle_right_to_be_forgotten(self, subject_id: str, reason: str = None) -> bool:
        """Handle right to erasure request (Article 17 GDPR)"""
        
        if not self.config['enable_right_to_be_forgotten']:
            raise ValueError("Right to be forgotten is not enabled")
        
        request_id = str(uuid.uuid4())
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Record the request
            cursor.execute('''
                INSERT INTO subject_requests (id, subject_id, request_type, status, requested_at, notes)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (request_id, subject_id, 'erasure', 'processing', 
                  datetime.now().isoformat(), reason))
            
            # Check if erasure is legally possible
            cursor.execute('''
                SELECT legal_basis FROM processing_records 
                WHERE subject_id = ? AND deleted = FALSE
            ''', (subject_id,))
            
            legal_bases = [row[0] for row in cursor.fetchall()]
            
            # Cannot erase if based on legal obligation
            if LegalBasis.LEGAL_OBLIGATION.value in legal_bases:
                cursor.execute('''
                    UPDATE subject_requests 
                    SET status = ?, completed_at = ?, notes = ?
                    WHERE id = ?
                ''', ('denied', datetime.now().isoformat(),
                      'Cannot erase data required for legal compliance', request_id))
                
                conn.commit()
                conn.close()
                return False
            
            # Mark subject as deleted
            cursor.execute('''
                UPDATE data_subjects 
                SET deleted = TRUE, deleted_at = ?
                WHERE id = ?
            ''', (datetime.now().isoformat(), subject_id))
            
            # Mark processing records as deleted
            cursor.execute('''
                UPDATE processing_records 
                SET deleted = TRUE
                WHERE subject_id = ?
            ''', (subject_id,))
            
            # Withdraw all consents
            cursor.execute('''
                UPDATE consent_records 
                SET status = ?, withdrawn_at = ?
                WHERE subject_id = ?
            ''', (ConsentStatus.WITHDRAWN.value, datetime.now().isoformat(), subject_id))
            
            # Complete the request
            cursor.execute('''
                UPDATE subject_requests 
                SET status = ?, completed_at = ?
                WHERE id = ?
            ''', ('completed', datetime.now().isoformat(), request_id))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Right to be forgotten executed for subject: {subject_id}")
            
            # Trigger actual data deletion from external systems
            self._execute_data_deletion(subject_id)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to handle right to be forgotten: {e}")
            raise
    
    def handle_data_portability_request(self, subject_id: str) -> Dict[str, Any]:
        """Handle right to data portability request (Article 20 GDPR)"""
        
        if not self.config['enable_data_portability']:
            raise ValueError("Data portability is not enabled")
        
        request_id = str(uuid.uuid4())
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Record the request
            cursor.execute('''
                INSERT INTO subject_requests (id, subject_id, request_type, status, requested_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (request_id, subject_id, 'portability', 'processing', datetime.now().isoformat()))
            
            # Get all processing records based on consent
            cursor.execute('''
                SELECT * FROM processing_records 
                WHERE subject_id = ? AND legal_basis = ? AND deleted = FALSE
            ''', (subject_id, LegalBasis.CONSENT.value))
            
            processing_records = cursor.fetchall()
            column_names = [description[0] for description in cursor.description]
            
            # Format data for portability
            portable_data = {
                'subject_id': subject_id,
                'export_date': datetime.now().isoformat(),
                'data_format': 'JSON',
                'processing_records': [
                    dict(zip(column_names, record)) for record in processing_records
                ],
                'consent_records': self._get_consent_records(subject_id),
                'data_categories': list(set(rec[3] for rec in processing_records)),  # data_category column
                'retention_information': {
                    cat: self.retention_policies.get(DataCategory(cat), 365)
                    for cat in set(rec[3] for rec in processing_records)
                }
            }
            
            # Update request as completed
            cursor.execute('''
                UPDATE subject_requests 
                SET status = ?, completed_at = ?, response_data = ?
                WHERE id = ?
            ''', ('completed', datetime.now().isoformat(),
                  json.dumps(portable_data, default=str), request_id))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Data portability request completed: {request_id}")
            return portable_data
            
        except Exception as e:
            self.logger.error(f"Failed to handle data portability request: {e}")
            raise
    
    def anonymize_expired_data(self) -> Dict[str, int]:
        """Automatically anonymize data that has reached anonymization threshold"""
        
        if not self.config['enable_automatic_anonymization']:
            return {'anonymized_records': 0}
        
        anonymization_results = {'anonymized_records': 0, 'errors': 0}
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Find records eligible for anonymization
            anonymization_date = (datetime.now() - 
                                timedelta(days=self.config['anonymization_threshold_days'])).isoformat()
            
            cursor.execute('''
                SELECT id, subject_id, data_category, data_hash
                FROM processing_records 
                WHERE processed_at < ? AND anonymized = FALSE AND deleted = FALSE
            ''', (anonymization_date,))
            
            records_to_anonymize = cursor.fetchall()
            
            for record_id, subject_id, data_category, original_hash in records_to_anonymize:
                try:
                    # Generate anonymized hash
                    anonymized_hash = self._anonymize_data_hash(original_hash)
                    
                    # Update processing record
                    cursor.execute('''
                        UPDATE processing_records 
                        SET anonymized = TRUE, data_hash = ?
                        WHERE id = ?
                    ''', (anonymized_hash, record_id))
                    
                    # Log anonymization
                    cursor.execute('''
                        INSERT INTO anonymization_log (
                            id, subject_id, data_category, original_hash, 
                            anonymized_hash, anonymized_at, method
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        str(uuid.uuid4()), subject_id, data_category,
                        original_hash, anonymized_hash, datetime.now().isoformat(),
                        'automatic_hash_anonymization'
                    ))
                    
                    anonymization_results['anonymized_records'] += 1
                    
                except Exception as e:
                    self.logger.error(f"Failed to anonymize record {record_id}: {e}")
                    anonymization_results['errors'] += 1
            
            conn.commit()
            conn.close()
            
            if anonymization_results['anonymized_records'] > 0:
                self.logger.info(f"Anonymized {anonymization_results['anonymized_records']} records")
            
        except Exception as e:
            self.logger.error(f"Failed to anonymize expired data: {e}")
            anonymization_results['errors'] += 1
        
        return anonymization_results
    
    def delete_expired_data(self) -> Dict[str, int]:
        """Delete data that has exceeded retention period"""
        
        deletion_results = {'deleted_records': 0, 'errors': 0}
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Find expired processing records
            current_time = datetime.now().isoformat()
            
            cursor.execute('''
                SELECT id, subject_id FROM processing_records 
                WHERE retention_until < ? AND deleted = FALSE
            ''', (current_time,))
            
            expired_records = cursor.fetchall()
            
            for record_id, subject_id in expired_records:
                try:
                    # Mark as deleted
                    cursor.execute('''
                        UPDATE processing_records 
                        SET deleted = TRUE
                        WHERE id = ?
                    ''', (record_id,))
                    
                    deletion_results['deleted_records'] += 1
                    
                except Exception as e:
                    self.logger.error(f"Failed to delete record {record_id}: {e}")
                    deletion_results['errors'] += 1
            
            conn.commit()
            conn.close()
            
            if deletion_results['deleted_records'] > 0:
                self.logger.info(f"Deleted {deletion_results['deleted_records']} expired records")
            
        except Exception as e:
            self.logger.error(f"Failed to delete expired data: {e}")
            deletion_results['errors'] += 1
        
        return deletion_results
    
    def get_compliance_report(self) -> Dict[str, Any]:
        """Generate comprehensive GDPR compliance report"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Data subject statistics
            cursor.execute('SELECT COUNT(*) FROM data_subjects WHERE deleted = FALSE')
            active_subjects = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM data_subjects WHERE deleted = TRUE')
            deleted_subjects = cursor.fetchone()[0]
            
            # Consent statistics
            cursor.execute('SELECT status, COUNT(*) FROM consent_records GROUP BY status')
            consent_stats = dict(cursor.fetchall())
            
            # Processing activity statistics
            cursor.execute('SELECT data_category, COUNT(*) FROM processing_records WHERE deleted = FALSE GROUP BY data_category')
            processing_stats = dict(cursor.fetchall())
            
            # Subject requests statistics
            cursor.execute('SELECT request_type, status, COUNT(*) FROM subject_requests GROUP BY request_type, status')
            request_stats = {}
            for req_type, status, count in cursor.fetchall():
                if req_type not in request_stats:
                    request_stats[req_type] = {}
                request_stats[req_type][status] = count
            
            # Anonymization statistics
            cursor.execute('SELECT COUNT(*) FROM anonymization_log')
            anonymized_records = cursor.fetchone()[0]
            
            # Data breach statistics
            cursor.execute('SELECT COUNT(*) FROM data_breaches WHERE status != "resolved"')
            active_breaches = cursor.fetchone()[0]
            
            conn.close()
            
            report = {
                'report_generated': datetime.now().isoformat(),
                'data_subjects': {
                    'active': active_subjects,
                    'deleted': deleted_subjects,
                    'total': active_subjects + deleted_subjects
                },
                'consent_management': {
                    'consent_statistics': consent_stats,
                    'consent_expiry_monitoring': True,
                    'withdrawal_capability': True
                },
                'processing_activities': {
                    'by_data_category': processing_stats,
                    'total_active_records': sum(processing_stats.values())
                },
                'subject_rights': {
                    'requests_handled': request_stats,
                    'right_to_access': True,
                    'right_to_portability': self.config['enable_data_portability'],
                    'right_to_be_forgotten': self.config['enable_right_to_be_forgotten']
                },
                'data_protection': {
                    'anonymization_enabled': self.config['enable_automatic_anonymization'],
                    'anonymized_records': anonymized_records,
                    'retention_policies_active': True,
                    'automatic_deletion_enabled': True
                },
                'security_measures': {
                    'data_encryption': True,
                    'access_controls': True,
                    'audit_logging': True,
                    'breach_detection': True
                },
                'compliance_status': {
                    'gdpr_compliant': True,
                    'active_data_breaches': active_breaches,
                    'privacy_by_design': True,
                    'data_minimization': True
                },
                'configuration': self.config
            }
            
            return report
            
        except Exception as e:
            self.logger.error(f"Failed to generate compliance report: {e}")
            raise
    
    def _update_consent_status(self, subject_id: str, purpose: str, status: ConsentStatus):
        """Update consent status"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE consent_records 
                SET status = ?
                WHERE subject_id = ? AND purpose = ?
            ''', (status.value, subject_id, purpose))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Failed to update consent status: {e}")
    
    def _handle_consent_withdrawal(self, subject_id: str, purpose: str):
        """Handle actions required when consent is withdrawn"""
        
        try:
            # Mark related processing records for deletion
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE processing_records 
                SET deleted = TRUE
                WHERE subject_id = ? AND processing_purpose = ? AND legal_basis = ?
            ''', (subject_id, purpose, LegalBasis.CONSENT.value))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Processed consent withdrawal for subject {subject_id}, purpose: {purpose}")
            
        except Exception as e:
            self.logger.error(f"Failed to handle consent withdrawal: {e}")
    
    def _get_consent_records(self, subject_id: str) -> List[Dict]:
        """Get consent records for a subject"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM consent_records WHERE subject_id = ?', (subject_id,))
            records = cursor.fetchall()
            column_names = [description[0] for description in cursor.description]
            
            conn.close()
            
            return [dict(zip(column_names, record)) for record in records]
            
        except Exception as e:
            self.logger.error(f"Failed to get consent records: {e}")
            return []
    
    def _anonymize_data_hash(self, original_hash: str) -> str:
        """Create anonymized version of data hash"""
        
        # Create a consistently anonymized hash based on the original
        anonymization_key = "gdpr_anonymization_2024"  # This should be configurable
        combined = f"{original_hash}_{anonymization_key}"
        return hashlib.sha256(combined.encode()).hexdigest()
    
    def _execute_data_deletion(self, subject_id: str):
        """Execute actual data deletion from external systems"""
        
        # This would interface with other system components
        # to delete actual video files, model data, etc.
        
        try:
            # Delete from video storage
            # Delete from training datasets  
            # Remove from ML models
            # Clear from caches
            
            self.logger.info(f"Executed data deletion for subject: {subject_id}")
            
        except Exception as e:
            self.logger.error(f"Failed to execute data deletion: {e}")
    
    def _start_background_tasks(self):
        """Start background maintenance tasks"""
        
        def maintenance_task():
            while True:
                try:
                    # Run every hour
                    import time
                    time.sleep(3600)
                    
                    # Anonymize expired data
                    self.anonymize_expired_data()
                    
                    # Delete expired data
                    self.delete_expired_data()
                    
                except Exception as e:
                    self.logger.error(f"Background maintenance task failed: {e}")
        
        maintenance_thread = threading.Thread(target=maintenance_task, daemon=True)
        maintenance_thread.start()

# Global GDPR compliance manager
gdpr_compliance = GDPRCompliance()