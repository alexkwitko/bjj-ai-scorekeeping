"""
Validation Dataset Creation and Management
Creates separate test sets for accurate model evaluation
"""

import numpy as np
import cv2
import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime
import random
import hashlib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

@dataclass
class ValidationSample:
    """Single validation sample"""
    id: str
    image_path: str
    true_label: str
    predicted_label: Optional[str]
    confidence: Optional[float]
    source: str
    verified: bool
    created_at: str

@dataclass
class ValidationResults:
    """Validation results for a model"""
    model_version: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: np.ndarray
    per_class_metrics: Dict[str, Dict[str, float]]
    total_samples: int
    validation_date: str

class ValidationDatasetManager:
    """
    Manages validation datasets for gesture recognition
    Ensures unbiased evaluation of model performance
    """
    
    def __init__(self, dataset_dir: str = "validation_dataset"):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        
        self.db_path = self.dataset_dir / "validation.db"
        self.images_dir = self.dataset_dir / "images"
        self.images_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize database
        self._init_database()
        
        # IBJJF gesture classes
        self.gesture_classes = [
            '2_points', '3_points', '4_points', 'advantage',
            'penalty_1_warning', 'penalty_2', 'penalty_3', 'penalty_4_dq',
            'start_combate', 'stop_parou', 'declare_winner', 'end_of_match',
            'no_gesture', 'invalid'
        ]
        
        # Target samples per class for balanced dataset
        self.target_samples_per_class = 50
        self.min_samples_per_class = 20
        
    def _init_database(self):
        """Initialize validation database"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Validation samples table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS validation_samples (
                id TEXT PRIMARY KEY,
                image_path TEXT NOT NULL,
                true_label TEXT NOT NULL,
                predicted_label TEXT,
                confidence REAL,
                source TEXT,
                verified BOOLEAN DEFAULT TRUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                used_in_training BOOLEAN DEFAULT FALSE
            )
        ''')
        
        # Validation results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS validation_results (
                id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                confusion_matrix TEXT,
                per_class_metrics TEXT,
                total_samples INTEGER,
                validation_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Sample metadata table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sample_metadata (
                sample_id TEXT PRIMARY KEY,
                original_video_id TEXT,
                frame_number INTEGER,
                timestamp_in_video REAL,
                detection_method TEXT,
                human_verifier TEXT,
                verification_confidence INTEGER,
                FOREIGN KEY (sample_id) REFERENCES validation_samples(id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def create_validation_dataset(self, training_data_source: str = "all") -> Dict:
        """
        Create a balanced validation dataset from available data
        
        Args:
            training_data_source: Source of data ('youtube', 'live_detection', 'manual', 'all')
            
        Returns:
            Dataset creation results
        """
        
        self.logger.info(f"Creating validation dataset from {training_data_source} sources")
        
        try:
            # Get available data
            available_samples = self._get_available_training_data(training_data_source)
            
            if not available_samples:
                return {
                    'success': False,
                    'error': 'No training data available for validation set creation'
                }
            
            # Split data to reserve portion for validation
            validation_samples = self._select_validation_samples(available_samples)
            
            # Save validation samples
            saved_count = 0
            for sample in validation_samples:
                if self._save_validation_sample(sample):
                    saved_count += 1
            
            # Get dataset statistics
            stats = self._get_dataset_statistics()
            
            result = {
                'success': True,
                'samples_created': saved_count,
                'total_available': len(available_samples),
                'dataset_stats': stats,
                'balanced': self._is_dataset_balanced(stats)
            }
            
            self.logger.info(f"Created validation dataset: {saved_count} samples")
            return result
            
        except Exception as e:
            self.logger.error(f"Error creating validation dataset: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _get_available_training_data(self, source: str) -> List[Dict]:
        """Get available training data from various sources"""
        
        samples = []
        
        try:
            # From YouTube training data
            if source in ['youtube', 'all']:
                youtube_samples = self._get_youtube_samples()
                samples.extend(youtube_samples)
            
            # From live detection corrections
            if source in ['live_detection', 'all']:
                live_samples = self._get_live_detection_samples()
                samples.extend(live_samples)
            
            # From manual annotations
            if source in ['manual', 'all']:
                manual_samples = self._get_manual_samples()
                samples.extend(manual_samples)
            
            # Remove duplicates
            samples = self._deduplicate_samples(samples)
            
            self.logger.info(f"Found {len(samples)} available training samples")
            return samples
            
        except Exception as e:
            self.logger.error(f"Error getting training data: {e}")
            return []
    
    def _get_youtube_samples(self) -> List[Dict]:
        """Get samples from YouTube training data"""
        
        samples = []
        
        try:
            # Check if YouTube training database exists
            youtube_db = Path("gesture_training.db")
            if not youtube_db.exists():
                return samples
            
            conn = sqlite3.connect(youtube_db)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id, image_data, gesture, confidence, verified, user_label, video_title
                FROM gesture_clips 
                WHERE verified = TRUE AND image_data IS NOT NULL
            ''')
            
            rows = cursor.fetchall()
            conn.close()
            
            for row in rows:
                clip_id, image_data, gesture, confidence, verified, user_label, video_title = row
                
                samples.append({
                    'id': f"youtube_{clip_id}",
                    'image_data': image_data,
                    'true_label': user_label or gesture,
                    'confidence': confidence,
                    'source': 'youtube_training',
                    'metadata': {
                        'video_title': video_title,
                        'verified': verified
                    }
                })
            
            self.logger.info(f"Found {len(samples)} YouTube samples")
            
        except Exception as e:
            self.logger.error(f"Error getting YouTube samples: {e}")
        
        return samples
    
    def _get_live_detection_samples(self) -> List[Dict]:
        """Get samples from live detection corrections"""
        
        samples = []
        
        try:
            # Check SQLite database for live detection data
            from database_sqlite import db
            
            if not db.test_connection():
                return samples
            
            conn = sqlite3.connect(db.db_path)
            cursor = conn.cursor()
            
            # Get training data if table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='training_data'")
            if cursor.fetchone():
                cursor.execute('''
                    SELECT id, image_data, gesture_type, verified
                    FROM training_data 
                    WHERE verified = TRUE AND image_data IS NOT NULL
                ''')
                
                rows = cursor.fetchall()
                
                for row in rows:
                    sample_id, image_data, gesture_type, verified = row
                    
                    samples.append({
                        'id': f"live_{sample_id}",
                        'image_data': image_data,
                        'true_label': gesture_type,
                        'confidence': 1.0,  # Human verified
                        'source': 'live_detection',
                        'metadata': {
                            'verified': verified
                        }
                    })
            
            conn.close()
            self.logger.info(f"Found {len(samples)} live detection samples")
            
        except Exception as e:
            self.logger.error(f"Error getting live detection samples: {e}")
        
        return samples
    
    def _get_manual_samples(self) -> List[Dict]:
        """Get manually annotated samples"""
        
        samples = []
        
        try:
            # Look for manual annotation files
            manual_dir = Path("manual_annotations")
            if manual_dir.exists():
                for json_file in manual_dir.glob("*.json"):
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    
                    for sample in data.get('samples', []):
                        samples.append({
                            'id': f"manual_{sample.get('id', hashlib.md5(str(sample).encode()).hexdigest()[:8])}",
                            'image_data': sample.get('image_data'),
                            'true_label': sample.get('label'),
                            'confidence': 1.0,
                            'source': 'manual_annotation',
                            'metadata': sample.get('metadata', {})
                        })
            
            self.logger.info(f"Found {len(samples)} manual samples")
            
        except Exception as e:
            self.logger.error(f"Error getting manual samples: {e}")
        
        return samples
    
    def _deduplicate_samples(self, samples: List[Dict]) -> List[Dict]:
        """Remove duplicate samples based on image content"""
        
        unique_samples = []
        seen_hashes = set()
        
        for sample in samples:
            # Create hash of image data
            image_data = sample.get('image_data', '')
            if image_data:
                content_hash = hashlib.md5(image_data.encode()).hexdigest()
                
                if content_hash not in seen_hashes:
                    seen_hashes.add(content_hash)
                    unique_samples.append(sample)
        
        removed_count = len(samples) - len(unique_samples)
        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} duplicate samples")
        
        return unique_samples
    
    def _select_validation_samples(self, available_samples: List[Dict]) -> List[Dict]:
        """Select balanced validation samples from available data"""
        
        # Group samples by class
        class_samples = {}
        for sample in available_samples:
            label = sample['true_label']
            if label not in class_samples:
                class_samples[label] = []
            class_samples[label].append(sample)
        
        validation_samples = []
        
        # Select samples for each class
        for gesture_class in self.gesture_classes:
            if gesture_class in class_samples:
                class_data = class_samples[gesture_class]
                
                # Determine number of samples to select
                available_count = len(class_data)
                target_count = min(self.target_samples_per_class, available_count)
                
                if target_count >= self.min_samples_per_class:
                    # Randomly sample
                    selected = random.sample(class_data, target_count)
                    validation_samples.extend(selected)
                    
                    self.logger.info(f"Selected {target_count} samples for {gesture_class}")
                else:
                    self.logger.warning(f"Insufficient samples for {gesture_class}: {available_count} < {self.min_samples_per_class}")
        
        return validation_samples
    
    def _save_validation_sample(self, sample: Dict) -> bool:
        """Save a validation sample to database and disk"""
        
        try:
            # Save image to disk
            image_filename = f"{sample['id']}.jpg"
            image_path = self.images_dir / image_filename
            
            # Decode and save image
            import base64
            image_data = base64.b64decode(sample['image_data'])
            image_array = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            
            cv2.imwrite(str(image_path), image)
            
            # Save to database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO validation_samples 
                (id, image_path, true_label, source, verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                sample['id'],
                str(image_path),
                sample['true_label'],
                sample['source'],
                True,
                datetime.now().isoformat()
            ))
            
            # Save metadata if available
            metadata = sample.get('metadata', {})
            if metadata:
                cursor.execute('''
                    INSERT OR REPLACE INTO sample_metadata
                    (sample_id, detection_method, verification_confidence)
                    VALUES (?, ?, ?)
                ''', (
                    sample['id'],
                    metadata.get('detection_method', 'unknown'),
                    int(sample.get('confidence', 0) * 100)
                ))
            
            conn.commit()
            conn.close()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving validation sample {sample['id']}: {e}")
            return False
    
    def validate_model(self, model, model_version: str) -> ValidationResults:
        """
        Validate a model against the validation dataset
        
        Args:
            model: Trained model to validate
            model_version: Version identifier for the model
            
        Returns:
            Validation results
        """
        
        self.logger.info(f"Validating model version {model_version}")
        
        try:
            # Load validation samples
            samples = self._load_validation_samples()
            
            if not samples:
                raise ValueError("No validation samples available")
            
            # Prepare data for validation
            X, y_true, sample_ids = self._prepare_validation_data(samples)
            
            # Make predictions
            y_pred_proba = model.predict(X, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            confidences = np.max(y_pred_proba, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
            cm = confusion_matrix(y_true, y_pred)
            
            # Per-class metrics
            per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average=None, labels=range(len(self.gesture_classes))
            )
            
            per_class_metrics = {}
            for i, gesture_class in enumerate(self.gesture_classes):
                per_class_metrics[gesture_class] = {
                    'precision': float(per_class_precision[i]) if i < len(per_class_precision) else 0.0,
                    'recall': float(per_class_recall[i]) if i < len(per_class_recall) else 0.0,
                    'f1_score': float(per_class_f1[i]) if i < len(per_class_f1) else 0.0
                }
            
            # Save predictions to database
            self._save_predictions(sample_ids, y_pred, confidences, model_version)
            
            # Create results object
            results = ValidationResults(
                model_version=model_version,
                accuracy=float(accuracy),
                precision=float(precision),
                recall=float(recall),
                f1_score=float(f1),
                confusion_matrix=cm,
                per_class_metrics=per_class_metrics,
                total_samples=len(samples),
                validation_date=datetime.now().isoformat()
            )
            
            # Save results to database
            self._save_validation_results(results)
            
            self.logger.info(f"Validation completed: Accuracy={accuracy:.3f}, F1={f1:.3f}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error validating model: {e}")
            raise
    
    def _load_validation_samples(self) -> List[ValidationSample]:
        """Load validation samples from database"""
        
        samples = []
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id, image_path, true_label, predicted_label, confidence, source, verified, created_at
                FROM validation_samples
                ORDER BY created_at
            ''')
            
            rows = cursor.fetchall()
            conn.close()
            
            for row in rows:
                sample = ValidationSample(*row)
                samples.append(sample)
            
            return samples
            
        except Exception as e:
            self.logger.error(f"Error loading validation samples: {e}")
            return samples
    
    def _prepare_validation_data(self, samples: List[ValidationSample]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare validation data for model input"""
        
        X = []
        y = []
        sample_ids = []
        
        # Label encoder
        label_to_idx = {label: i for i, label in enumerate(self.gesture_classes)}
        
        for sample in samples:
            try:
                # Load and preprocess image
                image = cv2.imread(sample.image_path)
                if image is None:
                    continue
                
                # Resize to model input size (assuming 64x64)
                image = cv2.resize(image, (64, 64))
                image = image.astype(np.float32) / 255.0
                
                X.append(image)
                y.append(label_to_idx.get(sample.true_label, 0))
                sample_ids.append(sample.id)
                
            except Exception as e:
                self.logger.error(f"Error preparing sample {sample.id}: {e}")
                continue
        
        return np.array(X), np.array(y), sample_ids
    
    def _save_predictions(self, sample_ids: List[str], predictions: np.ndarray, 
                         confidences: np.ndarray, model_version: str):
        """Save model predictions to database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            for sample_id, pred_idx, confidence in zip(sample_ids, predictions, confidences):
                predicted_label = self.gesture_classes[pred_idx] if pred_idx < len(self.gesture_classes) else 'unknown'
                
                cursor.execute('''
                    UPDATE validation_samples 
                    SET predicted_label = ?, confidence = ?
                    WHERE id = ?
                ''', (predicted_label, float(confidence), sample_id))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error saving predictions: {e}")
    
    def _save_validation_results(self, results: ValidationResults):
        """Save validation results to database"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            result_id = f"{results.model_version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            cursor.execute('''
                INSERT INTO validation_results
                (id, model_version, accuracy, precision, recall, f1_score, 
                 confusion_matrix, per_class_metrics, total_samples, validation_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                result_id,
                results.model_version,
                results.accuracy,
                results.precision,
                results.recall,
                results.f1_score,
                json.dumps(results.confusion_matrix.tolist()),
                json.dumps(results.per_class_metrics),
                results.total_samples,
                results.validation_date
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            self.logger.error(f"Error saving validation results: {e}")
    
    def _get_dataset_statistics(self) -> Dict:
        """Get validation dataset statistics"""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Total samples
            cursor.execute('SELECT COUNT(*) FROM validation_samples')
            total_samples = cursor.fetchone()[0]
            
            # Samples per class
            cursor.execute('''
                SELECT true_label, COUNT(*) 
                FROM validation_samples 
                GROUP BY true_label
                ORDER BY true_label
            ''')
            
            class_distribution = dict(cursor.fetchall())
            
            # Sources
            cursor.execute('''
                SELECT source, COUNT(*) 
                FROM validation_samples 
                GROUP BY source
            ''')
            
            source_distribution = dict(cursor.fetchall())
            
            conn.close()
            
            return {
                'total_samples': total_samples,
                'class_distribution': class_distribution,
                'source_distribution': source_distribution,
                'target_samples_per_class': self.target_samples_per_class
            }
            
        except Exception as e:
            self.logger.error(f"Error getting dataset statistics: {e}")
            return {}
    
    def _is_dataset_balanced(self, stats: Dict) -> bool:
        """Check if dataset is reasonably balanced"""
        
        class_dist = stats.get('class_distribution', {})
        if not class_dist:
            return False
        
        counts = list(class_dist.values())
        if not counts:
            return False
        
        min_count = min(counts)
        max_count = max(counts)
        
        # Consider balanced if ratio is less than 3:1
        return (max_count / max(min_count, 1)) < 3.0
    
    def get_validation_summary(self) -> Dict:
        """Get summary of validation dataset and results"""
        
        try:
            # Dataset statistics
            dataset_stats = self._get_dataset_statistics()
            
            # Latest validation results
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT model_version, accuracy, f1_score, total_samples, validation_date
                FROM validation_results
                ORDER BY validation_date DESC
                LIMIT 5
            ''')
            
            recent_results = [
                {
                    'model_version': row[0],
                    'accuracy': row[1],
                    'f1_score': row[2],
                    'total_samples': row[3],
                    'validation_date': row[4]
                }
                for row in cursor.fetchall()
            ]
            
            conn.close()
            
            return {
                'dataset_statistics': dataset_stats,
                'recent_validation_results': recent_results,
                'dataset_balanced': self._is_dataset_balanced(dataset_stats),
                'ready_for_validation': dataset_stats.get('total_samples', 0) >= 100
            }
            
        except Exception as e:
            self.logger.error(f"Error getting validation summary: {e}")
            return {}

# Global validation dataset manager
validation_manager = ValidationDatasetManager()