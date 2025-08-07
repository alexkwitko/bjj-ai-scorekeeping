"""
Data Validation System
Ensures data integrity and consistency across the BJJ scoring system
"""

import json
import re
import hashlib
import sqlite3
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2

@dataclass
class ValidationResult:
    """Result of data validation"""
    valid: bool
    errors: List[str]
    warnings: List[str]
    metadata: Dict[str, Any]
    timestamp: str

class DataValidator:
    """
    Comprehensive data validation system
    Validates matches, gestures, training data, and system integrity
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Validation rules and patterns
        self.validation_rules = {
            'match_data': {
                'required_fields': ['match_id', 'fighter1_name', 'fighter2_name', 'start_time'],
                'optional_fields': ['end_time', 'winner', 'final_score', 'tournament', 'division'],
                'field_types': {
                    'match_id': str,
                    'fighter1_name': str,
                    'fighter2_name': str,
                    'start_time': str,
                    'end_time': (str, type(None)),
                    'winner': (str, type(None)),
                    'tournament': (str, type(None)),
                    'division': (str, type(None))
                },
                'constraints': {
                    'fighter1_name': {'min_length': 2, 'max_length': 100, 'pattern': r'^[A-Za-z\s\-\.]+$'},
                    'fighter2_name': {'min_length': 2, 'max_length': 100, 'pattern': r'^[A-Za-z\s\-\.]+$'},
                    'winner': {'allowed_values': ['fighter1', 'fighter2', 'tie', None]},
                    'division': {'allowed_values': ['adult', 'master', 'juvenile', 'kids', None]}
                }
            },
            'gesture_data': {
                'required_fields': ['gesture_type', 'confidence', 'timestamp'],
                'optional_fields': ['bounding_box', 'image_data', 'verified', 'source'],
                'field_types': {
                    'gesture_type': str,
                    'confidence': (float, int),
                    'timestamp': str,
                    'verified': (bool, type(None)),
                    'source': (str, type(None))
                },
                'constraints': {
                    'gesture_type': {
                        'allowed_values': [
                            '2_points', '3_points', '4_points', 'advantage',
                            'penalty_1_warning', 'penalty_2', 'penalty_3', 'penalty_4_dq',
                            'start_combate', 'stop_parou', 'declare_winner', 'end_of_match',
                            'no_gesture', 'invalid'
                        ]
                    },
                    'confidence': {'min_value': 0.0, 'max_value': 1.0}
                }
            },
            'score_data': {
                'required_fields': ['fighter1_score', 'fighter2_score'],
                'optional_fields': ['fighter1_advantages', 'fighter2_advantages', 'fighter1_penalties', 'fighter2_penalties'],
                'field_types': {
                    'fighter1_score': int,
                    'fighter2_score': int,
                    'fighter1_advantages': (int, type(None)),
                    'fighter2_advantages': (int, type(None)),
                    'fighter1_penalties': (int, type(None)),
                    'fighter2_penalties': (int, type(None))
                },
                'constraints': {
                    'fighter1_score': {'min_value': 0, 'max_value': 50},
                    'fighter2_score': {'min_value': 0, 'max_value': 50},
                    'fighter1_advantages': {'min_value': 0, 'max_value': 20},
                    'fighter2_advantages': {'min_value': 0, 'max_value': 20},
                    'fighter1_penalties': {'min_value': 0, 'max_value': 4},
                    'fighter2_penalties': {'min_value': 0, 'max_value': 4}
                }
            }
        }
        
        # Database schema validation
        self.required_tables = [
            'matches', 'match_events', 'detected_gestures', 'training_data'
        ]
        
        # Image validation parameters
        self.image_validation = {
            'min_width': 32,
            'max_width': 4096,
            'min_height': 32,
            'max_height': 4096,
            'max_file_size_mb': 10,
            'allowed_formats': ['.jpg', '.jpeg', '.png', '.bmp']
        }
        
        # Validation history
        self.validation_history = []
        
    def validate_match_data(self, match_data: Dict) -> ValidationResult:
        """
        Validate match data structure and content
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': 'match_data', 'record_count': 1}
        
        try:
            rules = self.validation_rules['match_data']
            
            # Check required fields
            for field in rules['required_fields']:
                if field not in match_data:
                    errors.append(f"Missing required field: {field}")
                elif match_data[field] is None or match_data[field] == '':
                    errors.append(f"Required field cannot be empty: {field}")
            
            # Check field types
            for field, expected_type in rules['field_types'].items():
                if field in match_data and match_data[field] is not None:
                    if isinstance(expected_type, tuple):
                        if not isinstance(match_data[field], expected_type):
                            errors.append(f"Field {field} has invalid type. Expected {expected_type}, got {type(match_data[field])}")
                    else:
                        if not isinstance(match_data[field], expected_type):
                            errors.append(f"Field {field} has invalid type. Expected {expected_type}, got {type(match_data[field])}")
            
            # Check constraints
            for field, constraints in rules['constraints'].items():
                if field in match_data and match_data[field] is not None:
                    value = match_data[field]
                    
                    # String length constraints
                    if 'min_length' in constraints:
                        if len(str(value)) < constraints['min_length']:
                            errors.append(f"Field {field} is too short. Minimum length: {constraints['min_length']}")
                    
                    if 'max_length' in constraints:
                        if len(str(value)) > constraints['max_length']:
                            errors.append(f"Field {field} is too long. Maximum length: {constraints['max_length']}")
                    
                    # Pattern matching
                    if 'pattern' in constraints:
                        if not re.match(constraints['pattern'], str(value)):
                            errors.append(f"Field {field} does not match required pattern")
                    
                    # Allowed values
                    if 'allowed_values' in constraints:
                        if value not in constraints['allowed_values']:
                            errors.append(f"Field {field} has invalid value. Allowed: {constraints['allowed_values']}")
            
            # Business logic validation
            if 'fighter1_name' in match_data and 'fighter2_name' in match_data:
                if match_data['fighter1_name'].lower() == match_data['fighter2_name'].lower():
                    errors.append("Fighter names cannot be identical")
            
            # Timestamp validation
            if 'start_time' in match_data:
                try:
                    start_time = datetime.fromisoformat(match_data['start_time'].replace('Z', '+00:00'))
                    if start_time > datetime.now():
                        warnings.append("Match start time is in the future")
                except ValueError:
                    errors.append("Invalid start_time format. Expected ISO format")
            
            if 'end_time' in match_data and match_data['end_time']:
                try:
                    end_time = datetime.fromisoformat(match_data['end_time'].replace('Z', '+00:00'))
                    if 'start_time' in match_data:
                        start_time = datetime.fromisoformat(match_data['start_time'].replace('Z', '+00:00'))
                        if end_time <= start_time:
                            errors.append("Match end time must be after start time")
                except ValueError:
                    errors.append("Invalid end_time format. Expected ISO format")
            
            metadata['fields_validated'] = len(match_data)
            
        except Exception as e:
            errors.append(f"Validation error: {str(e)}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def validate_gesture_data(self, gesture_data: Dict) -> ValidationResult:
        """
        Validate gesture detection data
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': 'gesture_data', 'record_count': 1}
        
        try:
            rules = self.validation_rules['gesture_data']
            
            # Check required fields
            for field in rules['required_fields']:
                if field not in gesture_data:
                    errors.append(f"Missing required field: {field}")
                elif gesture_data[field] is None or gesture_data[field] == '':
                    errors.append(f"Required field cannot be empty: {field}")
            
            # Check field types
            for field, expected_type in rules['field_types'].items():
                if field in gesture_data and gesture_data[field] is not None:
                    if isinstance(expected_type, tuple):
                        if not isinstance(gesture_data[field], expected_type):
                            errors.append(f"Field {field} has invalid type")
                    else:
                        if not isinstance(gesture_data[field], expected_type):
                            errors.append(f"Field {field} has invalid type")
            
            # Check constraints
            for field, constraints in rules['constraints'].items():
                if field in gesture_data and gesture_data[field] is not None:
                    value = gesture_data[field]
                    
                    # Allowed values
                    if 'allowed_values' in constraints:
                        if value not in constraints['allowed_values']:
                            errors.append(f"Invalid gesture type: {value}")
                    
                    # Numeric constraints
                    if 'min_value' in constraints and 'max_value' in constraints:
                        if not (constraints['min_value'] <= value <= constraints['max_value']):
                            errors.append(f"Field {field} value out of range: {value}")
            
            # Confidence validation
            if 'confidence' in gesture_data:
                confidence = gesture_data['confidence']
                if confidence < 0.1:
                    warnings.append("Very low confidence detection")
                elif confidence < 0.5:
                    warnings.append("Low confidence detection")
            
            # Timestamp validation
            if 'timestamp' in gesture_data:
                try:
                    timestamp = datetime.fromisoformat(gesture_data['timestamp'].replace('Z', '+00:00'))
                    age_minutes = (datetime.now() - timestamp.replace(tzinfo=None)).total_seconds() / 60
                    if age_minutes > 60:
                        warnings.append("Gesture timestamp is over 1 hour old")
                except ValueError:
                    errors.append("Invalid timestamp format")
            
            # Image data validation
            if 'image_data' in gesture_data and gesture_data['image_data']:
                image_validation = self._validate_image_data(gesture_data['image_data'])
                if not image_validation['valid']:
                    errors.extend(image_validation['errors'])
                warnings.extend(image_validation['warnings'])
            
            metadata['confidence'] = gesture_data.get('confidence', 0.0)
            metadata['gesture_type'] = gesture_data.get('gesture_type', 'unknown')
            
        except Exception as e:
            errors.append(f"Validation error: {str(e)}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def validate_score_data(self, score_data: Dict) -> ValidationResult:
        """
        Validate scoring data and IBJJF rules compliance
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': 'score_data', 'record_count': 1}
        
        try:
            rules = self.validation_rules['score_data']
            
            # Check required fields
            for field in rules['required_fields']:
                if field not in score_data:
                    errors.append(f"Missing required field: {field}")
                elif score_data[field] is None:
                    errors.append(f"Required field cannot be null: {field}")
            
            # Check field types and constraints
            for field, expected_type in rules['field_types'].items():
                if field in score_data and score_data[field] is not None:
                    if not isinstance(score_data[field], expected_type):
                        errors.append(f"Field {field} has invalid type")
                    
                    # Check numeric constraints
                    if field in rules['constraints']:
                        value = score_data[field]
                        constraints = rules['constraints'][field]
                        
                        if 'min_value' in constraints and value < constraints['min_value']:
                            errors.append(f"Field {field} below minimum value: {constraints['min_value']}")
                        
                        if 'max_value' in constraints and value > constraints['max_value']:
                            errors.append(f"Field {field} above maximum value: {constraints['max_value']}")
            
            # IBJJF scoring rules validation
            if 'fighter1_score' in score_data and 'fighter2_score' in score_data:
                f1_score = score_data['fighter1_score']
                f2_score = score_data['fighter2_score']
                
                # Check for impossible score combinations
                if f1_score > 0 and f2_score > 0:
                    score_diff = abs(f1_score - f2_score)
                    if score_diff > 20:  # Very high score difference
                        warnings.append("Unusually high score difference")
            
            # Penalty validation
            if 'fighter1_penalties' in score_data and score_data['fighter1_penalties']:
                if score_data['fighter1_penalties'] >= 4:
                    warnings.append("Fighter 1 has disqualifying penalties")
            
            if 'fighter2_penalties' in score_data and score_data['fighter2_penalties']:
                if score_data['fighter2_penalties'] >= 4:
                    warnings.append("Fighter 2 has disqualifying penalties")
            
            # Calculate total score for metadata
            total_points = score_data.get('fighter1_score', 0) + score_data.get('fighter2_score', 0)
            metadata['total_points'] = total_points
            metadata['score_differential'] = abs(score_data.get('fighter1_score', 0) - score_data.get('fighter2_score', 0))
            
        except Exception as e:
            errors.append(f"Validation error: {str(e)}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def validate_database_integrity(self, db_path: str = None) -> ValidationResult:
        """
        Validate database structure and referential integrity
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': 'database_integrity'}
        
        try:
            # Use SQLite database for validation
            if not db_path:
                db_path = "bjj_scoring.db"
            
            if not Path(db_path).exists():
                errors.append(f"Database file not found: {db_path}")
                return ValidationResult(
                    valid=False,
                    errors=errors,
                    warnings=warnings,
                    metadata=metadata,
                    timestamp=datetime.now().isoformat()
                )
            
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Check required tables exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            existing_tables = [row[0] for row in cursor.fetchall()]
            
            for required_table in self.required_tables:
                if required_table not in existing_tables:
                    errors.append(f"Missing required table: {required_table}")
            
            metadata['existing_tables'] = existing_tables
            
            # Check table row counts
            table_counts = {}
            for table in existing_tables:
                if table in self.required_tables:
                    cursor.execute(f"SELECT COUNT(*) FROM {table}")
                    count = cursor.fetchone()[0]
                    table_counts[table] = count
            
            metadata['table_counts'] = table_counts
            
            # Check for orphaned records
            orphan_checks = [
                {
                    'table': 'match_events',
                    'foreign_key': 'match_id',
                    'reference_table': 'matches',
                    'reference_key': 'id'
                },
                {
                    'table': 'detected_gestures', 
                    'foreign_key': 'match_id',
                    'reference_table': 'matches',
                    'reference_key': 'id'
                }
            ]
            
            for check in orphan_checks:
                if check['table'] in existing_tables and check['reference_table'] in existing_tables:
                    cursor.execute(f"""
                        SELECT COUNT(*) FROM {check['table']} 
                        WHERE {check['foreign_key']} NOT IN (
                            SELECT {check['reference_key']} FROM {check['reference_table']}
                        )
                    """)
                    orphan_count = cursor.fetchone()[0]
                    
                    if orphan_count > 0:
                        warnings.append(f"Found {orphan_count} orphaned records in {check['table']}")
            
            # Check for duplicate records
            if 'matches' in existing_tables:
                cursor.execute("""
                    SELECT COUNT(*) FROM matches 
                    GROUP BY fighter1_name, fighter2_name, start_time 
                    HAVING COUNT(*) > 1
                """)
                duplicate_matches = cursor.fetchall()
                if duplicate_matches:
                    warnings.append(f"Found {len(duplicate_matches)} potential duplicate matches")
            
            # Check data consistency
            if 'match_events' in existing_tables:
                cursor.execute("""
                    SELECT COUNT(*) FROM match_events 
                    WHERE points < 0 OR advantages < 0 OR penalties < 0
                """)
                invalid_scores = cursor.fetchone()[0]
                if invalid_scores > 0:
                    errors.append(f"Found {invalid_scores} records with negative scores")
            
            conn.close()
            
        except Exception as e:
            errors.append(f"Database validation error: {str(e)}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def validate_training_data(self, training_data: List[Dict]) -> ValidationResult:
        """
        Validate machine learning training data
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': 'training_data', 'record_count': len(training_data)}
        
        try:
            if not training_data:
                errors.append("Training data is empty")
                return ValidationResult(
                    valid=False,
                    errors=errors,
                    warnings=warnings,
                    metadata=metadata,
                    timestamp=datetime.now().isoformat()
                )
            
            # Check data distribution
            gesture_counts = {}
            total_samples = len(training_data)
            
            for sample in training_data:
                # Validate individual sample
                sample_validation = self.validate_gesture_data(sample)
                if not sample_validation.valid:
                    errors.extend([f"Sample error: {error}" for error in sample_validation.errors])
                
                # Count gesture types
                gesture_type = sample.get('gesture_type', 'unknown')
                gesture_counts[gesture_type] = gesture_counts.get(gesture_type, 0) + 1
            
            metadata['gesture_distribution'] = gesture_counts
            metadata['unique_gestures'] = len(gesture_counts)
            
            # Check for data imbalance
            if gesture_counts:
                max_count = max(gesture_counts.values())
                min_count = min(gesture_counts.values())
                imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
                
                metadata['imbalance_ratio'] = imbalance_ratio
                
                if imbalance_ratio > 10:
                    warnings.append(f"High data imbalance detected (ratio: {imbalance_ratio:.1f})")
                elif imbalance_ratio > 5:
                    warnings.append(f"Moderate data imbalance detected (ratio: {imbalance_ratio:.1f})")
            
            # Check minimum samples per class
            min_samples_per_class = 10
            for gesture_type, count in gesture_counts.items():
                if count < min_samples_per_class:
                    warnings.append(f"Insufficient samples for {gesture_type}: {count} (minimum: {min_samples_per_class})")
            
            # Check for verified samples
            verified_count = sum(1 for sample in training_data if sample.get('verified', False))
            verification_rate = verified_count / total_samples if total_samples > 0 else 0
            
            metadata['verification_rate'] = verification_rate
            
            if verification_rate < 0.5:
                warnings.append(f"Low verification rate: {verification_rate:.1%}")
            
        except Exception as e:
            errors.append(f"Training data validation error: {str(e)}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def validate_system_configuration(self, config_data: Dict) -> ValidationResult:
        """
        Validate system configuration data
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': 'system_config'}
        
        try:
            # Required configuration sections
            required_sections = ['database', 'ml_models', 'detection', 'scoring']
            
            for section in required_sections:
                if section not in config_data:
                    errors.append(f"Missing configuration section: {section}")
            
            # Validate database configuration
            if 'database' in config_data:
                db_config = config_data['database']
                required_db_fields = ['host', 'port', 'database', 'user']
                
                for field in required_db_fields:
                    if field not in db_config:
                        errors.append(f"Missing database configuration field: {field}")
                
                # Validate port number
                if 'port' in db_config:
                    try:
                        port = int(db_config['port'])
                        if not (1 <= port <= 65535):
                            errors.append("Database port must be between 1 and 65535")
                    except (ValueError, TypeError):
                        errors.append("Database port must be a valid integer")
            
            # Validate ML model configuration
            if 'ml_models' in config_data:
                ml_config = config_data['ml_models']
                
                if 'confidence_threshold' in ml_config:
                    threshold = ml_config['confidence_threshold']
                    if not isinstance(threshold, (int, float)) or not (0 <= threshold <= 1):
                        errors.append("ML confidence threshold must be between 0 and 1")
            
            # Validate detection configuration
            if 'detection' in config_data:
                detection_config = config_data['detection']
                
                if 'frame_rate' in detection_config:
                    fps = detection_config['frame_rate']
                    if not isinstance(fps, (int, float)) or fps <= 0:
                        errors.append("Detection frame rate must be positive")
                
                if 'max_detection_age_seconds' in detection_config:
                    max_age = detection_config['max_detection_age_seconds']
                    if not isinstance(max_age, (int, float)) or max_age <= 0:
                        errors.append("Max detection age must be positive")
            
            metadata['config_sections'] = list(config_data.keys())
            
        except Exception as e:
            errors.append(f"Configuration validation error: {str(e)}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def _validate_image_data(self, image_data: str) -> Dict:
        """
        Validate base64 encoded image data
        """
        
        result = {'valid': True, 'errors': [], 'warnings': []}
        
        try:
            import base64
            
            # Decode base64
            try:
                img_bytes = base64.b64decode(image_data)
            except Exception:
                result['errors'].append("Invalid base64 encoding")
                result['valid'] = False
                return result
            
            # Check file size
            size_mb = len(img_bytes) / (1024 * 1024)
            if size_mb > self.image_validation['max_file_size_mb']:
                result['errors'].append(f"Image too large: {size_mb:.1f}MB (max: {self.image_validation['max_file_size_mb']}MB)")
                result['valid'] = False
            
            # Try to decode as image
            try:
                img_array = np.frombuffer(img_bytes, np.uint8)
                image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                if image is None:
                    result['errors'].append("Cannot decode image data")
                    result['valid'] = False
                    return result
                
                # Check dimensions
                height, width = image.shape[:2]
                
                if width < self.image_validation['min_width']:
                    result['errors'].append(f"Image width too small: {width}px (min: {self.image_validation['min_width']}px)")
                    result['valid'] = False
                
                if height < self.image_validation['min_height']:
                    result['errors'].append(f"Image height too small: {height}px (min: {self.image_validation['min_height']}px)")
                    result['valid'] = False
                
                if width > self.image_validation['max_width']:
                    result['warnings'].append(f"Image width very large: {width}px")
                
                if height > self.image_validation['max_height']:
                    result['warnings'].append(f"Image height very large: {height}px")
                
                # Check aspect ratio
                aspect_ratio = width / height
                if aspect_ratio > 5 or aspect_ratio < 0.2:
                    result['warnings'].append(f"Unusual aspect ratio: {aspect_ratio:.2f}")
                
            except Exception as e:
                result['errors'].append(f"Image processing error: {str(e)}")
                result['valid'] = False
        
        except Exception as e:
            result['errors'].append(f"Image validation error: {str(e)}")
            result['valid'] = False
        
        return result
    
    def validate_batch_data(self, data_list: List[Dict], data_type: str) -> ValidationResult:
        """
        Validate a batch of data records
        """
        
        errors = []
        warnings = []
        metadata = {'validation_type': f'batch_{data_type}', 'record_count': len(data_list)}
        
        valid_count = 0
        error_count = 0
        warning_count = 0
        
        validation_methods = {
            'match': self.validate_match_data,
            'gesture': self.validate_gesture_data,
            'score': self.validate_score_data
        }
        
        if data_type not in validation_methods:
            errors.append(f"Unknown data type: {data_type}")
            return ValidationResult(
                valid=False,
                errors=errors,
                warnings=warnings,
                metadata=metadata,
                timestamp=datetime.now().isoformat()
            )
        
        validation_method = validation_methods[data_type]
        
        try:
            for i, data_item in enumerate(data_list):
                result = validation_method(data_item)
                
                if result.valid:
                    valid_count += 1
                else:
                    error_count += 1
                    for error in result.errors:
                        errors.append(f"Record {i}: {error}")
                
                warning_count += len(result.warnings)
                for warning in result.warnings:
                    warnings.append(f"Record {i}: {warning}")
            
            metadata.update({
                'valid_records': valid_count,
                'error_records': error_count,
                'total_warnings': warning_count,
                'success_rate': valid_count / len(data_list) if data_list else 0
            })
            
        except Exception as e:
            errors.append(f"Batch validation error: {str(e)}")
        
        return ValidationResult(
            valid=error_count == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
    
    def generate_validation_report(self, validation_results: List[ValidationResult]) -> Dict:
        """
        Generate comprehensive validation report
        """
        
        report = {
            'report_generated': datetime.now().isoformat(),
            'total_validations': len(validation_results),
            'summary': {
                'passed': 0,
                'failed': 0,
                'total_errors': 0,
                'total_warnings': 0
            },
            'validation_types': {},
            'common_errors': {},
            'common_warnings': {},
            'recommendations': []
        }
        
        try:
            for result in validation_results:
                # Update summary
                if result.valid:
                    report['summary']['passed'] += 1
                else:
                    report['summary']['failed'] += 1
                
                report['summary']['total_errors'] += len(result.errors)
                report['summary']['total_warnings'] += len(result.warnings)
                
                # Group by validation type
                val_type = result.metadata.get('validation_type', 'unknown')
                if val_type not in report['validation_types']:
                    report['validation_types'][val_type] = {
                        'total': 0,
                        'passed': 0,
                        'failed': 0,
                        'errors': 0,
                        'warnings': 0
                    }
                
                type_stats = report['validation_types'][val_type]
                type_stats['total'] += 1
                type_stats['errors'] += len(result.errors)
                type_stats['warnings'] += len(result.warnings)
                
                if result.valid:
                    type_stats['passed'] += 1
                else:
                    type_stats['failed'] += 1
                
                # Count common errors and warnings
                for error in result.errors:
                    report['common_errors'][error] = report['common_errors'].get(error, 0) + 1
                
                for warning in result.warnings:
                    report['common_warnings'][warning] = report['common_warnings'].get(warning, 0) + 1
            
            # Generate recommendations
            if report['summary']['total_errors'] > 0:
                report['recommendations'].append("Address validation errors before proceeding with data processing")
            
            if report['summary']['total_warnings'] > report['summary']['total_errors'] * 2:
                report['recommendations'].append("High warning count indicates potential data quality issues")
            
            # Most common issues
            if report['common_errors']:
                most_common_error = max(report['common_errors'], key=report['common_errors'].get)
                report['recommendations'].append(f"Most common error: {most_common_error}")
            
            # Success rate
            success_rate = report['summary']['passed'] / report['total_validations'] if report['total_validations'] > 0 else 0
            report['success_rate'] = success_rate
            
            if success_rate < 0.8:
                report['recommendations'].append("Low validation success rate indicates systematic data issues")
            elif success_rate < 0.95:
                report['recommendations'].append("Moderate validation issues detected - review data quality processes")
        
        except Exception as e:
            report['error'] = f"Report generation error: {str(e)}"
        
        return report

# Global data validator
data_validator = DataValidator()