"""
Self-Evolving Machine Learning System for BJJ Control Gestures
Focuses on referee control gestures (advantage, stop/pause, winner, penalties)
Automatically collects data, trains models, and improves accuracy over time
"""

import os
import json
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import mediapipe as mp
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import threading
import schedule
import time
import logging
import hashlib
from dataclasses import dataclass, asdict
import pandas as pd
import sqlite3

# Import control gesture types from our hybrid system
from control_gesture_classifier import ControlGesture, GestureFeatures

@dataclass 
class ControlGestureDataPoint:
    """Structure for control gesture training data collection"""
    timestamp: datetime
    match_id: str
    frame_hash: str
    
    # Input features (consistent with control_gesture_classifier.py)
    pose_landmarks: List[float]      # 132 features (33 landmarks * 4)
    hand_landmarks: List[float]      # 126 features (2 hands * 21 landmarks * 3)
    gesture_dynamics: List[float]    # 20 temporal features  
    spatial_features: List[float]    # 30 spatial relationship features
    
    # Labels (control gestures only)
    actual_gesture: str             # ControlGesture enum value
    gesture_confidence: float       # Confidence of detection
    
    # Context information
    match_time_seconds: float
    match_state: str               # 'started', 'paused', 'ended'
    
    # Validation data
    referee_confirmed: bool
    referee_id: Optional[str]
    correction_applied: bool
    corrected_gesture: Optional[str]

class ControlGestureEvolutionSystem:
    """
    Self-learning system for control gesture recognition
    Focuses specifically on referee control gestures (not scoring)
    """
    
    def __init__(self, data_dir: str = "ml_evolution_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.models_dir = self.data_dir / "models"
        self.training_data_dir = self.data_dir / "training_data"
        self.evaluation_dir = self.data_dir / "evaluations"
        
        for dir in [self.models_dir, self.training_data_dir, self.evaluation_dir]:
            dir.mkdir(exist_ok=True)
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        
        self.logger = logging.getLogger(__name__)
        
        # Model versioning
        self.current_model_version = self.get_latest_model_version()
        self.models = {}
        
        # Data collection settings
        self.min_training_samples = 1000  # Minimum samples before retraining
        self.retrain_interval_hours = 24  # Retrain every 24 hours
        self.confidence_threshold_for_learning = 0.7
        
        # Performance tracking for control gestures
        self.performance_metrics = {
            'control_gesture_accuracy': [],
            'advantage_precision': [],
            'stop_pause_precision': [],
            'winner_declaration_precision': [],
            'false_positive_rate': [],
            'false_negative_rate': [],
            'gesture_confusion_matrix': []
        }
        
        # Initialize database for training data
        self.init_training_database()
        
        # Load or create models
        self.load_or_create_models()
        
        # Start continuous learning thread
        self.learning_active = False
        self.learning_thread = None
        
    def init_training_database(self):
        """Initialize SQLite database for training data storage"""
        db_path = self.data_dir / "training_data.db"
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        
        # Create control gesture training data table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS control_gesture_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                match_id TEXT,
                frame_hash TEXT UNIQUE,
                
                -- Input features (308 total features)
                pose_landmarks TEXT,           -- 132 features
                hand_landmarks TEXT,           -- 126 features  
                gesture_dynamics TEXT,         -- 20 features
                spatial_features TEXT,         -- 30 features
                
                -- Control gesture labels
                actual_gesture TEXT,           -- ControlGesture enum value
                gesture_confidence REAL,
                
                -- Context
                match_time_seconds REAL,
                match_state TEXT,
                
                -- Validation
                referee_confirmed BOOLEAN DEFAULT 0,
                referee_id TEXT,
                correction_applied BOOLEAN DEFAULT 0,
                corrected_gesture TEXT,
                
                -- Model performance
                model_version INTEGER,
                model_prediction TEXT,
                prediction_confidence REAL,
                prediction_correct BOOLEAN
            )
        """)
        
        # Create model performance table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS model_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version INTEGER,
                training_date DATETIME DEFAULT CURRENT_TIMESTAMP,
                total_samples INTEGER,
                accuracy REAL,
                precision_score REAL,
                recall_score REAL,
                f1_score REAL,
                confusion_matrix TEXT,
                model_path TEXT
            )
        """)
        
        self.conn.commit()
    
    def collect_control_gesture_data(self, 
                                    frame: np.ndarray,
                                    detected_gesture: ControlGesture,
                                    confidence: float,
                                    match_id: str,
                                    match_time_seconds: float,
                                    match_state: str,
                                    referee_confirmed: bool = False,
                                    referee_id: Optional[str] = None) -> bool:
        """
        Collect and store control gesture training data from live matches
        """
        try:
            # Generate frame hash to avoid duplicates
            frame_hash = hashlib.md5(frame.tobytes()).hexdigest()
            
            # Extract control gesture features from frame  
            gesture_features = self.extract_control_gesture_features(frame)
            
            if not gesture_features:
                return False
            
            # Store in database
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT OR IGNORE INTO control_gesture_data (
                    match_id, frame_hash, pose_landmarks, hand_landmarks,
                    gesture_dynamics, spatial_features, actual_gesture,
                    gesture_confidence, match_time_seconds, match_state,
                    referee_confirmed, referee_id, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match_id,
                frame_hash,
                json.dumps(gesture_features.pose_landmarks.tolist()),
                json.dumps(gesture_features.hand_landmarks.tolist()),
                json.dumps(gesture_features.gesture_dynamics.tolist()),
                json.dumps(gesture_features.spatial_features.tolist()),
                detected_gesture.value,
                confidence,
                match_time_seconds,
                match_state,
                referee_confirmed,
                referee_id,
                self.current_model_version
            ))
            
            self.conn.commit()
            
            # Save frame for visual validation if high-value data
            if referee_confirmed or confidence > 0.9:
                self.save_control_gesture_frame(frame, frame_hash, detected_gesture.value)
            
            self.logger.info(f"Control gesture data collected: {detected_gesture.value} (confidence: {confidence:.2f})")
            
            # Check if we should trigger retraining
            if self.should_retrain():
                self.schedule_retraining()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to collect control gesture data: {e}")
            return False
    
    def extract_control_gesture_features(self, frame: np.ndarray) -> Optional[GestureFeatures]:
        """
        Extract control gesture features using the same method as control_gesture_classifier
        """
        try:
            # Use the control gesture classifier's feature extraction
            from control_gesture_classifier import ControlGestureClassifier
            
            # Create temporary classifier just for feature extraction
            temp_classifier = ControlGestureClassifier()
            gesture_features = temp_classifier.extract_features(frame)
            
            return gesture_features
            
        except Exception as e:
            self.logger.error(f"Control gesture feature extraction failed: {e}")
            return None
    
    def create_control_gesture_model(self) -> keras.Model:
        """
        Create neural network for control gesture recognition
        Uses same architecture as control_gesture_classifier for consistency
        """
        # Number of control gesture classes
        num_classes = len(ControlGesture)
        
        model = models.Sequential([
            layers.Input(shape=(308,)),  # 132+126+20+30 features
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.BatchNormalization(),
            
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.BatchNormalization(),
            
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.1),
            
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        return model
    
    def train_models(self, min_samples: int = 1000) -> Dict[str, float]:
        """
        Train all models with collected data
        """
        try:
            self.logger.info("Starting model training...")
            
            # Get training data from database
            df = pd.read_sql_query("""
                SELECT * FROM training_data 
                WHERE referee_confirmed = 1 OR confidence_score > 0.8
                ORDER BY timestamp DESC
                LIMIT 10000
            """, self.conn)
            
            if len(df) < min_samples:
                self.logger.warning(f"Not enough training samples: {len(df)} < {min_samples}")
                return {}
            
            # Prepare features and labels
            X, y_submission, y_penalty, y_scoring = self.prepare_training_data(df)
            
            if X is None:
                return {}
            
            results = {}
            
            # Train submission model
            if len(np.unique(y_submission)) > 1:
                results['submission'] = self.train_single_model(
                    X, y_submission, 'submission', self.create_submission_detection_model()
                )
            
            # Train penalty model
            if len(np.unique(y_penalty)) > 1:
                results['penalty'] = self.train_single_model(
                    X, y_penalty, 'penalty', self.create_penalty_detection_model()
                )
            
            # Train scoring model
            if len(np.unique(y_scoring)) > 1:
                results['scoring'] = self.train_single_model(
                    X, y_scoring, 'scoring', self.create_scoring_model()
                )
            
            # Update model version
            if results:
                self.current_model_version += 1
                self.save_model_performance(results)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            return {}
    
    def train_single_model(self, X, y, model_type: str, model: keras.Model) -> Dict:
        """
        Train a single model with cross-validation
        """
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            
            # Save scaler
            scaler_path = self.models_dir / f"{model_type}_scaler_v{self.current_model_version}.pkl"
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            
            # Convert labels to categorical
            num_classes = len(np.unique(y))
            y_train_cat = keras.utils.to_categorical(y_train, num_classes)
            y_test_cat = keras.utils.to_categorical(y_test, num_classes)
            
            # Callbacks
            early_stop = callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            )
            
            reduce_lr = callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001
            )
            
            # Train model
            history = model.fit(
                X_train, y_train_cat,
                validation_data=(X_test, y_test_cat),
                epochs=100,
                batch_size=32,
                callbacks=[early_stop, reduce_lr],
                verbose=0
            )
            
            # Evaluate
            test_loss, test_accuracy, test_precision, test_recall = model.evaluate(
                X_test, y_test_cat, verbose=0
            )
            
            # Calculate F1 score
            f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall + 1e-7)
            
            # Save model
            model_path = self.models_dir / f"{model_type}_model_v{self.current_model_version}.h5"
            model.save(model_path)
            
            # Generate confusion matrix
            y_pred = np.argmax(model.predict(X_test), axis=1)
            cm = confusion_matrix(y_test, y_pred)
            
            results = {
                'accuracy': test_accuracy,
                'precision': test_precision,
                'recall': test_recall,
                'f1_score': f1_score,
                'loss': test_loss,
                'confusion_matrix': cm.tolist(),
                'model_path': str(model_path),
                'training_samples': len(X_train),
                'test_samples': len(X_test)
            }
            
            self.logger.info(f"{model_type} model trained: Accuracy={test_accuracy:.3f}, F1={f1_score:.3f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Single model training failed: {e}")
            return {}
    
    def prepare_training_data(self, df: pd.DataFrame) -> Tuple:
        """
        Prepare training data from database records
        """
        try:
            X = []
            y_submission = []
            y_penalty = []
            y_scoring = []
            
            for _, row in df.iterrows():
                # Combine all features
                features = []
                features.extend(json.loads(row['hand_landmarks'])[:200] if row['hand_landmarks'] else [0]*200)
                features.extend(json.loads(row['pose_landmarks'])[:200] if row['pose_landmarks'] else [0]*200)
                features.extend(json.loads(row['finger_counts'])[:10] if row['finger_counts'] else [0]*10)
                features.extend(json.loads(row['hand_positions'])[:20] if row['hand_positions'] else [0]*20)
                features.extend(json.loads(row['joint_angles'])[:50] if row['joint_angles'] else [0]*50)
                features.extend(json.loads(row['movement_vectors'])[:20] if row['movement_vectors'] else [0]*20)
                
                # Ensure consistent feature size
                if len(features) < 500:
                    features.extend([0] * (500 - len(features)))
                elif len(features) > 500:
                    features = features[:500]
                
                X.append(features)
                
                # Parse labels
                action = row['corrected_label'] if row['correction_applied'] else row['actual_action']
                
                # Submission labels
                if 'submission' in action:
                    details = json.loads(row['action_details'])
                    submission_type = details.get('type', 'tap_out')
                    y_submission.append(['tap_out', 'choke', 'joint_lock', 'verbal'].index(submission_type))
                else:
                    y_submission.append(4)  # none
                
                # Penalty labels
                if 'penalty' in action:
                    details = json.loads(row['action_details'])
                    penalty_type = details.get('type', 'stalling')
                    y_penalty.append(self.get_penalty_label(penalty_type))
                else:
                    y_penalty.append(0)  # none
                
                # Scoring labels
                if 'score' in action:
                    details = json.loads(row['action_details'])
                    fingers = details.get('fingers', 0)
                    y_scoring.append(min(fingers, 5))
                else:
                    y_scoring.append(5)  # none
            
            return np.array(X), np.array(y_submission), np.array(y_penalty), np.array(y_scoring)
            
        except Exception as e:
            self.logger.error(f"Data preparation failed: {e}")
            return None, None, None, None
    
    def predict_action(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Predict action from frame using current models
        """
        try:
            features = self.extract_features(frame)
            if not features:
                return {'error': 'Feature extraction failed'}
            
            # Prepare feature vector
            feature_vector = []
            feature_vector.extend(features['hand_landmarks'][:200] if features['hand_landmarks'] else [0]*200)
            feature_vector.extend(features['pose_landmarks'][:200] if features['pose_landmarks'] else [0]*200)
            feature_vector.extend(features['finger_counts'][:10] if features['finger_counts'] else [0]*10)
            feature_vector.extend(features['hand_positions'][:20] if features['hand_positions'] else [0]*20)
            feature_vector.extend(features['joint_angles'][:50] if features['joint_angles'] else [0]*50)
            feature_vector.extend(features['movement_vectors'][:20] if features['movement_vectors'] else [0]*20)
            
            # Ensure consistent size
            if len(feature_vector) < 500:
                feature_vector.extend([0] * (500 - len(feature_vector)))
            elif len(feature_vector) > 500:
                feature_vector = feature_vector[:500]
            
            feature_vector = np.array(feature_vector).reshape(1, -1)
            
            predictions = {}
            
            # Submission prediction
            if 'submission' in self.models:
                model = self.models['submission']['model']
                scaler = self.models['submission']['scaler']
                feature_scaled = scaler.transform(feature_vector)
                
                submission_pred = model.predict(feature_scaled)[0]
                submission_class = np.argmax(submission_pred)
                submission_confidence = submission_pred[submission_class]
                
                if submission_class < 4:  # Not 'none'
                    predictions['submission'] = {
                        'type': ['tap_out', 'choke', 'joint_lock', 'verbal'][submission_class],
                        'confidence': float(submission_confidence)
                    }
            
            # Penalty prediction
            if 'penalty' in self.models:
                model = self.models['penalty']['model']
                scaler = self.models['penalty']['scaler']
                feature_scaled = scaler.transform(feature_vector)
                
                penalty_pred = model.predict(feature_scaled)[0]
                penalty_class = np.argmax(penalty_pred)
                penalty_confidence = penalty_pred[penalty_class]
                
                if penalty_class > 0:  # Not 'none'
                    predictions['penalty'] = {
                        'type': self.get_penalty_name(penalty_class),
                        'confidence': float(penalty_confidence)
                    }
            
            # Scoring prediction
            if 'scoring' in self.models:
                model = self.models['scoring']['model']
                scaler = self.models['scoring']['scaler']
                feature_scaled = scaler.transform(feature_vector)
                
                scoring_pred = model.predict(feature_scaled)[0]
                scoring_class = np.argmax(scoring_pred)
                scoring_confidence = scoring_pred[scoring_class]
                
                if scoring_class < 5:  # Not 'none'
                    predictions['scoring'] = {
                        'fingers': int(scoring_class),
                        'confidence': float(scoring_confidence)
                    }
            
            return predictions
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return {'error': str(e)}
    
    def apply_referee_correction(self,
                                frame_hash: str,
                                corrected_action: str,
                                referee_id: str) -> bool:
        """
        Apply referee correction to improve model
        """
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                UPDATE training_data
                SET correction_applied = 1,
                    corrected_label = ?,
                    referee_id = ?,
                    referee_confirmed = 1
                WHERE frame_hash = ?
            """, (corrected_action, referee_id, frame_hash))
            
            self.conn.commit()
            
            self.logger.info(f"Referee correction applied: {corrected_action}")
            
            # Trigger immediate retraining if significant corrections
            correction_count = cursor.execute("""
                SELECT COUNT(*) FROM training_data
                WHERE correction_applied = 1
                AND timestamp > datetime('now', '-1 hour')
            """).fetchone()[0]
            
            if correction_count >= 10:
                self.schedule_retraining(immediate=True)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to apply correction: {e}")
            return False
    
    def start_continuous_learning(self):
        """
        Start automated continuous learning process
        """
        if self.learning_active:
            return
        
        self.learning_active = True
        
        def learning_loop():
            # Schedule periodic retraining
            schedule.every(self.retrain_interval_hours).hours.do(self.retrain_models)
            
            # Schedule performance evaluation
            schedule.every(6).hours.do(self.evaluate_model_performance)
            
            # Schedule data cleanup
            schedule.every(24).hours.do(self.cleanup_old_data)
            
            while self.learning_active:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
        
        self.learning_thread = threading.Thread(target=learning_loop, daemon=True)
        self.learning_thread.start()
        
        self.logger.info("Continuous learning started")
    
    def stop_continuous_learning(self):
        """
        Stop continuous learning process
        """
        self.learning_active = False
        if self.learning_thread:
            self.learning_thread.join(timeout=5)
        
        self.logger.info("Continuous learning stopped")
    
    def retrain_models(self):
        """
        Retrain all models with latest data
        """
        try:
            self.logger.info("Starting scheduled model retraining...")
            
            results = self.train_models(min_samples=self.min_training_samples)
            
            if results:
                # Load new models
                self.load_or_create_models()
                
                # Notify about improvements
                for model_type, metrics in results.items():
                    self.logger.info(f"{model_type} model retrained: Accuracy={metrics['accuracy']:.3f}")
                
                # Save training report
                self.save_training_report(results)
            
        except Exception as e:
            self.logger.error(f"Scheduled retraining failed: {e}")
    
    def evaluate_model_performance(self) -> Dict:
        """
        Evaluate current model performance on recent data
        """
        try:
            # Get recent predictions vs actual outcomes
            df = pd.read_sql_query("""
                SELECT actual_action, model_prediction, confidence_score
                FROM training_data
                WHERE model_version = ?
                AND timestamp > datetime('now', '-6 hours')
            """, self.conn, params=(self.current_model_version,))
            
            if len(df) < 10:
                return {}
            
            # Calculate metrics
            correct_predictions = df[df['actual_action'] == df['model_prediction']]
            accuracy = len(correct_predictions) / len(df)
            
            # Calculate confidence calibration
            high_confidence = df[df['confidence_score'] > 0.8]
            if len(high_confidence) > 0:
                high_conf_accuracy = len(high_confidence[high_confidence['actual_action'] == high_confidence['model_prediction']]) / len(high_confidence)
            else:
                high_conf_accuracy = 0
            
            metrics = {
                'timestamp': datetime.now().isoformat(),
                'model_version': self.current_model_version,
                'total_predictions': len(df),
                'overall_accuracy': accuracy,
                'high_confidence_accuracy': high_conf_accuracy,
                'average_confidence': df['confidence_score'].mean()
            }
            
            # Store metrics
            self.performance_metrics['submission_accuracy'].append(accuracy)
            
            # Check if model is degrading
            if accuracy < 0.7 and len(df) > 100:
                self.logger.warning(f"Model performance degrading: {accuracy:.2f}")
                self.schedule_retraining(immediate=True)
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Performance evaluation failed: {e}")
            return {}
    
    def schedule_retraining(self, immediate: bool = False):
        """
        Schedule model retraining
        """
        if immediate:
            threading.Thread(target=self.retrain_models, daemon=True).start()
        else:
            # Will be handled by scheduled job
            pass
    
    def should_retrain(self) -> bool:
        """
        Determine if retraining is needed
        """
        try:
            # Check sample count
            cursor = self.conn.cursor()
            new_samples = cursor.execute("""
                SELECT COUNT(*) FROM training_data
                WHERE model_version IS NULL OR model_version < ?
            """, (self.current_model_version,)).fetchone()[0]
            
            # Check time since last training
            last_training = cursor.execute("""
                SELECT MAX(training_date) FROM model_performance
            """).fetchone()[0]
            
            if last_training:
                last_training_date = datetime.fromisoformat(last_training)
                hours_since_training = (datetime.now() - last_training_date).total_seconds() / 3600
            else:
                hours_since_training = float('inf')
            
            return (new_samples >= self.min_training_samples or 
                   hours_since_training >= self.retrain_interval_hours)
            
        except Exception as e:
            self.logger.error(f"Retrain check failed: {e}")
            return False
    
    def load_or_create_models(self):
        """
        Load existing models or create new ones
        """
        try:
            model_types = ['submission', 'penalty', 'scoring']
            
            for model_type in model_types:
                model_path = self.models_dir / f"{model_type}_model_v{self.current_model_version}.h5"
                scaler_path = self.models_dir / f"{model_type}_scaler_v{self.current_model_version}.pkl"
                
                if model_path.exists() and scaler_path.exists():
                    # Load existing model
                    model = keras.models.load_model(model_path)
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    
                    self.models[model_type] = {
                        'model': model,
                        'scaler': scaler,
                        'version': self.current_model_version
                    }
                    
                    self.logger.info(f"Loaded {model_type} model v{self.current_model_version}")
                else:
                    # Create new model
                    if model_type == 'submission':
                        model = self.create_submission_detection_model()
                    elif model_type == 'penalty':
                        model = self.create_penalty_detection_model()
                    else:
                        model = self.create_scoring_model()
                    
                    self.models[model_type] = {
                        'model': model,
                        'scaler': StandardScaler(),
                        'version': 0
                    }
                    
                    self.logger.info(f"Created new {model_type} model")
                    
        except Exception as e:
            self.logger.error(f"Model loading failed: {e}")
    
    def get_latest_model_version(self) -> int:
        """
        Get the latest model version number
        """
        try:
            cursor = self.conn.cursor() if hasattr(self, 'conn') else None
            if cursor:
                version = cursor.execute("""
                    SELECT MAX(model_version) FROM model_performance
                """).fetchone()[0]
                return version if version else 1
            return 1
        except:
            return 1
    
    def save_model_performance(self, results: Dict):
        """
        Save model performance metrics to database
        """
        try:
            for model_type, metrics in results.items():
                cursor = self.conn.cursor()
                cursor.execute("""
                    INSERT INTO model_performance (
                        model_version, total_samples, accuracy,
                        precision_score, recall_score, f1_score,
                        confusion_matrix, model_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    self.current_model_version,
                    metrics.get('training_samples', 0) + metrics.get('test_samples', 0),
                    metrics.get('accuracy', 0),
                    metrics.get('precision', 0),
                    metrics.get('recall', 0),
                    metrics.get('f1_score', 0),
                    json.dumps(metrics.get('confusion_matrix', [])),
                    metrics.get('model_path', '')
                ))
            
            self.conn.commit()
            
        except Exception as e:
            self.logger.error(f"Failed to save model performance: {e}")
    
    def save_training_report(self, results: Dict):
        """
        Save detailed training report
        """
        try:
            report_path = self.evaluation_dir / f"training_report_v{self.current_model_version}.json"
            
            report = {
                'version': self.current_model_version,
                'timestamp': datetime.now().isoformat(),
                'results': results,
                'data_statistics': self.get_data_statistics(),
                'performance_history': self.performance_metrics
            }
            
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Failed to save training report: {e}")
    
    def get_data_statistics(self) -> Dict:
        """
        Get statistics about training data
        """
        try:
            cursor = self.conn.cursor()
            
            stats = {
                'total_samples': cursor.execute("SELECT COUNT(*) FROM training_data").fetchone()[0],
                'referee_confirmed': cursor.execute("SELECT COUNT(*) FROM training_data WHERE referee_confirmed = 1").fetchone()[0],
                'corrections_applied': cursor.execute("SELECT COUNT(*) FROM training_data WHERE correction_applied = 1").fetchone()[0],
                'unique_matches': cursor.execute("SELECT COUNT(DISTINCT match_id) FROM training_data").fetchone()[0],
                'action_distribution': {}
            }
            
            # Get action distribution
            action_counts = cursor.execute("""
                SELECT actual_action, COUNT(*) as count
                FROM training_data
                GROUP BY actual_action
            """).fetchall()
            
            for action, count in action_counts:
                stats['action_distribution'][action] = count
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Failed to get data statistics: {e}")
            return {}
    
    def cleanup_old_data(self, days_to_keep: int = 30):
        """
        Clean up old training data to manage storage
        """
        try:
            cursor = self.conn.cursor()
            
            # Delete old unconfirmed data
            cursor.execute("""
                DELETE FROM training_data
                WHERE referee_confirmed = 0
                AND confidence_score < 0.7
                AND timestamp < datetime('now', '-? days')
            """, (days_to_keep,))
            
            deleted_count = cursor.rowcount
            self.conn.commit()
            
            if deleted_count > 0:
                self.logger.info(f"Cleaned up {deleted_count} old training records")
                
        except Exception as e:
            self.logger.error(f"Data cleanup failed: {e}")
    
    def save_control_gesture_frame(self, frame: np.ndarray, frame_hash: str, gesture: str):
        """
        Save important control gesture frames for manual review and validation
        """
        try:
            frames_dir = self.training_data_dir / "control_gesture_frames" / gesture
            frames_dir.mkdir(parents=True, exist_ok=True)
            
            frame_path = frames_dir / f"{frame_hash}.jpg"
            cv2.imwrite(str(frame_path), frame)
            
        except Exception as e:
            self.logger.error(f"Failed to save control gesture frame: {e}")
    
    def export_training_dataset(self, output_path: str) -> bool:
        """
        Export training dataset for external analysis
        """
        try:
            df = pd.read_sql_query("SELECT * FROM training_data", self.conn)
            df.to_csv(output_path, index=False)
            
            self.logger.info(f"Exported {len(df)} training samples to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Dataset export failed: {e}")
            return False
    
    def get_model_info(self) -> Dict:
        """
        Get information about current models
        """
        info = {
            'current_version': self.current_model_version,
            'models': {},
            'performance': self.performance_metrics,
            'data_stats': self.get_data_statistics()
        }
        
        for model_type, model_data in self.models.items():
            info['models'][model_type] = {
                'version': model_data['version'],
                'loaded': model_data['model'] is not None
            }
        
        return info
    
    # Helper methods
    def calculate_finger_count(self, hand_landmarks) -> int:
        """Calculate number of extended fingers"""
        # Simplified finger counting logic
        return 0  # Implement actual logic
    
    def calculate_joint_angles(self, pose_landmarks) -> List[float]:
        """Calculate joint angles from pose"""
        # Simplified joint angle calculation
        return [0.0] * 50  # Implement actual logic
    
    def pad_features(self, features: Dict) -> Dict:
        """Pad features to consistent size"""
        # Implement padding logic
        return features
    
    def get_penalty_label(self, penalty_type: str) -> int:
        """Convert penalty type to label"""
        penalty_types = ['none', 'stalling', 'lack_of_combativity', 'illegal_grip', 
                        'forbidden_technique', 'unsportsmanlike', 'boundary', 'other']
        return penalty_types.index(penalty_type) if penalty_type in penalty_types else 0
    
    def get_penalty_name(self, label: int) -> str:
        """Convert penalty label to name"""
        penalty_types = ['none', 'stalling', 'lack_of_combativity', 'illegal_grip',
                        'forbidden_technique', 'unsportsmanlike', 'boundary', 'other']
        return penalty_types[label] if label < len(penalty_types) else 'unknown'


# Global control gesture evolution system instance
control_gesture_evolution = None

def initialize_control_gesture_evolution(data_dir: str = "control_gesture_evolution_data"):
    """Initialize the control gesture evolution system"""
    global control_gesture_evolution
    control_gesture_evolution = ControlGestureEvolutionSystem(data_dir)
    control_gesture_evolution.start_continuous_learning()
    return control_gesture_evolution