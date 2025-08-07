"""
Continuous Learning System
Automatically improves model performance from new data
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import schedule
import pickle

@dataclass
class LearningMetrics:
    """Metrics for continuous learning performance"""
    accuracy_before: float
    accuracy_after: float
    improvement: float
    training_samples: int
    training_time: float
    model_version: str
    timestamp: str

class ContinuousLearningSystem:
    """
    Implements continuous learning for gesture recognition
    Automatically retrains models with new verified data
    """
    
    def __init__(self, model_dir: str = "models/continuous"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Learning parameters
        self.min_samples_for_training = 100  # Minimum new samples before retraining
        self.max_training_frequency = timedelta(hours=6)  # Max once per 6 hours
        self.validation_split = 0.2
        self.improvement_threshold = 0.02  # 2% minimum improvement
        
        # Model state
        self.current_model = None
        self.model_version = "1.0.0"
        self.last_training_time = None
        self.learning_history = []
        
        # Data management
        self.new_training_data = []
        self.validation_data = []
        
        # Performance tracking
        self.performance_metrics = {
            'total_retrainings': 0,
            'successful_improvements': 0,
            'average_improvement': 0.0,
            'last_accuracy': 0.0
        }
        
        # Load existing model and data
        self._load_model_state()
        
        # Schedule automatic learning
        self._setup_learning_schedule()
        
    def add_training_sample(self, image_data: np.ndarray, gesture_label: str, 
                           confidence: float = 1.0, source: str = "manual_correction") -> bool:
        """
        Add a new training sample from user corrections
        
        Args:
            image_data: Processed image features
            gesture_label: Correct gesture label
            confidence: Confidence in the label (from human verification)
            source: Source of the data
            
        Returns:
            True if sample was added successfully
        """
        
        try:
            # Validate inputs
            if image_data is None or gesture_label is None:
                return False
            
            # Create training sample
            sample = {
                'image_data': image_data,
                'label': gesture_label,
                'confidence': confidence,
                'source': source,
                'timestamp': datetime.now().isoformat(),
                'verified': True  # All manually corrected data is verified
            }
            
            self.new_training_data.append(sample)
            
            self.logger.info(f"Added training sample: {gesture_label} from {source}")
            
            # Check if we should trigger learning
            if len(self.new_training_data) >= self.min_samples_for_training:
                self._check_learning_trigger()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error adding training sample: {e}")
            return False
    
    def add_batch_samples(self, samples: List[Dict]) -> int:
        """
        Add multiple training samples at once
        
        Args:
            samples: List of sample dictionaries with image_data, label, confidence
            
        Returns:
            Number of samples successfully added
        """
        
        added_count = 0
        
        for sample in samples:
            if self.add_training_sample(
                sample.get('image_data'),
                sample.get('label'),
                sample.get('confidence', 1.0),
                sample.get('source', 'batch_import')
            ):
                added_count += 1
        
        self.logger.info(f"Added {added_count}/{len(samples)} batch samples")
        return added_count
    
    def trigger_learning(self, force: bool = False) -> Dict:
        """
        Trigger continuous learning process
        
        Args:
            force: Force learning even if conditions aren't met
            
        Returns:
            Learning results dictionary
        """
        
        if not force and not self._should_trigger_learning():
            return {
                'success': False,
                'reason': 'Learning conditions not met',
                'new_samples': len(self.new_training_data),
                'min_required': self.min_samples_for_training,
                'time_since_last': self._time_since_last_training()
            }
        
        self.logger.info("Starting continuous learning process")
        
        try:
            # Prepare training data
            training_ready = self._prepare_training_data()
            if not training_ready:
                return {
                    'success': False,
                    'reason': 'Failed to prepare training data'
                }
            
            # Evaluate current model performance
            baseline_accuracy = self._evaluate_current_model()
            
            # Train improved model
            new_model, training_metrics = self._train_improved_model()
            
            if new_model is None:
                return {
                    'success': False,
                    'reason': 'Model training failed'
                }
            
            # Evaluate new model
            new_accuracy = self._evaluate_model(new_model)
            
            # Check if improvement is significant
            improvement = new_accuracy - baseline_accuracy
            
            if improvement >= self.improvement_threshold or force:
                # Accept new model
                self._deploy_new_model(new_model, new_accuracy)
                
                # Record learning metrics
                metrics = LearningMetrics(
                    accuracy_before=baseline_accuracy,
                    accuracy_after=new_accuracy,
                    improvement=improvement,
                    training_samples=len(self.new_training_data),
                    training_time=training_metrics.get('training_time', 0),
                    model_version=self.model_version,
                    timestamp=datetime.now().isoformat()
                )
                
                self.learning_history.append(metrics)
                self._update_performance_metrics(metrics)
                
                # Clear used training data
                self.new_training_data = []
                self.last_training_time = datetime.now()
                
                self.logger.info(f"Learning successful! Improvement: {improvement:.3f}")
                
                return {
                    'success': True,
                    'improvement': improvement,
                    'new_accuracy': new_accuracy,
                    'previous_accuracy': baseline_accuracy,
                    'model_version': self.model_version,
                    'training_samples': metrics.training_samples
                }
            
            else:
                self.logger.info(f"Improvement too small: {improvement:.3f} < {self.improvement_threshold}")
                
                return {
                    'success': False,
                    'reason': f'Improvement too small: {improvement:.3f}',
                    'new_accuracy': new_accuracy,
                    'previous_accuracy': baseline_accuracy
                }
                
        except Exception as e:
            self.logger.error(f"Continuous learning failed: {e}")
            return {
                'success': False,
                'reason': f'Learning process error: {str(e)}'
            }
    
    def _should_trigger_learning(self) -> bool:
        """Check if learning should be triggered"""
        
        # Check minimum samples
        if len(self.new_training_data) < self.min_samples_for_training:
            return False
        
        # Check time since last training
        if self.last_training_time:
            time_diff = datetime.now() - self.last_training_time
            if time_diff < self.max_training_frequency:
                return False
        
        return True
    
    def _check_learning_trigger(self):
        """Check if we should automatically trigger learning"""
        
        if self._should_trigger_learning():
            # Run learning in background thread
            learning_thread = threading.Thread(target=self._background_learning)
            learning_thread.daemon = True
            learning_thread.start()
    
    def _background_learning(self):
        """Run learning in background"""
        
        try:
            result = self.trigger_learning()
            
            if result['success']:
                self.logger.info(f"Background learning completed: {result['improvement']:.3f} improvement")
            else:
                self.logger.debug(f"Background learning skipped: {result.get('reason', 'Unknown')}")
                
        except Exception as e:
            self.logger.error(f"Background learning error: {e}")
    
    def _prepare_training_data(self) -> bool:
        """Prepare training data for learning"""
        
        try:
            if not self.new_training_data:
                return False
            
            # Convert to arrays
            X = np.array([sample['image_data'] for sample in self.new_training_data])
            y = [sample['label'] for sample in self.new_training_data]
            
            # Encode labels
            from sklearn.preprocessing import LabelEncoder
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Split into training and validation
            split_idx = int(len(X) * (1 - self.validation_split))
            
            self.train_X = X[:split_idx]
            self.train_y = y_encoded[:split_idx]
            self.val_X = X[split_idx:]
            self.val_y = y_encoded[split_idx:]
            
            self.logger.info(f"Prepared {len(self.train_X)} training, {len(self.val_X)} validation samples")
            return True
            
        except Exception as e:
            self.logger.error(f"Error preparing training data: {e}")
            return False
    
    def _evaluate_current_model(self) -> float:
        """Evaluate current model on validation data"""
        
        try:
            if self.current_model is None or len(self.val_X) == 0:
                return 0.0
            
            # Evaluate model
            predictions = self.current_model.predict(self.val_X, verbose=0)
            predicted_classes = np.argmax(predictions, axis=1)
            
            accuracy = np.mean(predicted_classes == self.val_y)
            return float(accuracy)
            
        except Exception as e:
            self.logger.error(f"Error evaluating current model: {e}")
            return 0.0
    
    def _train_improved_model(self) -> Tuple[Optional[keras.Model], Dict]:
        """Train an improved model with new data"""
        
        try:
            start_time = time.time()
            
            # Create model architecture
            model = self._create_model_architecture()
            
            # If we have a current model, use transfer learning
            if self.current_model is not None:
                model = self._apply_transfer_learning(model, self.current_model)
            
            # Train model
            history = model.fit(
                self.train_X, self.train_y,
                validation_data=(self.val_X, self.val_y),
                epochs=50,
                batch_size=32,
                verbose=0,
                callbacks=[
                    keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                    keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
                ]
            )
            
            training_time = time.time() - start_time
            
            training_metrics = {
                'training_time': training_time,
                'final_accuracy': max(history.history['val_accuracy']),
                'epochs_trained': len(history.history['loss'])
            }
            
            self.logger.info(f"Model training completed in {training_time:.1f}s")
            return model, training_metrics
            
        except Exception as e:
            self.logger.error(f"Error training improved model: {e}")
            return None, {}
    
    def _create_model_architecture(self) -> keras.Model:
        """Create model architecture for gesture recognition"""
        
        # Simple CNN architecture for gesture classification
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(128, (3, 3), activation='relu'),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(len(self.label_encoder.classes_), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _apply_transfer_learning(self, new_model: keras.Model, old_model: keras.Model) -> keras.Model:
        """Apply transfer learning from old model to new model"""
        
        try:
            # Copy weights from compatible layers
            for i, layer in enumerate(new_model.layers[:-1]):  # Exclude final layer
                if i < len(old_model.layers) - 1:
                    try:
                        old_weights = old_model.layers[i].get_weights()
                        if old_weights:
                            layer.set_weights(old_weights)
                    except:
                        pass  # Skip if shapes don't match
            
            return new_model
            
        except Exception as e:
            self.logger.error(f"Transfer learning error: {e}")
            return new_model
    
    def _evaluate_model(self, model: keras.Model) -> float:
        """Evaluate a model on validation data"""
        
        try:
            if len(self.val_X) == 0:
                return 0.0
            
            predictions = model.predict(self.val_X, verbose=0)
            predicted_classes = np.argmax(predictions, axis=1)
            
            accuracy = np.mean(predicted_classes == self.val_y)
            return float(accuracy)
            
        except Exception as e:
            self.logger.error(f"Error evaluating model: {e}")
            return 0.0
    
    def _deploy_new_model(self, model: keras.Model, accuracy: float):
        """Deploy new model as current model"""
        
        try:
            # Save old model as backup
            if self.current_model is not None:
                backup_path = self.model_dir / f"backup_model_{self.model_version}.h5"
                self.current_model.save(backup_path)
            
            # Update model version
            self.model_version = self._increment_version(self.model_version)
            
            # Save new model
            model_path = self.model_dir / f"gesture_model_{self.model_version}.h5"
            model.save(model_path)
            
            # Update current model
            self.current_model = model
            self.performance_metrics['last_accuracy'] = accuracy
            self.performance_metrics['total_retrainings'] += 1
            
            # Save model state
            self._save_model_state()
            
            self.logger.info(f"Deployed new model version {self.model_version} with accuracy {accuracy:.3f}")
            
        except Exception as e:
            self.logger.error(f"Error deploying new model: {e}")
    
    def _increment_version(self, version: str) -> str:
        """Increment semantic version string"""
        
        try:
            parts = version.split('.')
            patch = int(parts[2]) + 1
            return f"{parts[0]}.{parts[1]}.{patch}"
        except:
            return f"{version}.1"
    
    def _update_performance_metrics(self, metrics: LearningMetrics):
        """Update performance tracking metrics"""
        
        if metrics.improvement > 0:
            self.performance_metrics['successful_improvements'] += 1
        
        # Update average improvement
        improvements = [m.improvement for m in self.learning_history if m.improvement > 0]
        if improvements:
            self.performance_metrics['average_improvement'] = np.mean(improvements)
    
    def _time_since_last_training(self) -> Optional[timedelta]:
        """Get time since last training"""
        
        if self.last_training_time:
            return datetime.now() - self.last_training_time
        return None
    
    def _setup_learning_schedule(self):
        """Setup automatic learning schedule"""
        
        # Schedule learning checks
        schedule.every(1).hours.do(self._check_learning_trigger)
        
        # Run scheduler in background
        def run_scheduler():
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
        
        scheduler_thread = threading.Thread(target=run_scheduler)
        scheduler_thread.daemon = True
        scheduler_thread.start()
    
    def _save_model_state(self):
        """Save model state to disk"""
        
        try:
            state = {
                'model_version': self.model_version,
                'last_training_time': self.last_training_time.isoformat() if self.last_training_time else None,
                'performance_metrics': self.performance_metrics,
                'learning_history': [
                    {
                        'accuracy_before': m.accuracy_before,
                        'accuracy_after': m.accuracy_after,
                        'improvement': m.improvement,
                        'training_samples': m.training_samples,
                        'training_time': m.training_time,
                        'model_version': m.model_version,
                        'timestamp': m.timestamp
                    }
                    for m in self.learning_history
                ]
            }
            
            with open(self.model_dir / 'learning_state.json', 'w') as f:
                json.dump(state, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Error saving model state: {e}")
    
    def _load_model_state(self):
        """Load model state from disk"""
        
        try:
            state_file = self.model_dir / 'learning_state.json'
            
            if state_file.exists():
                with open(state_file, 'r') as f:
                    state = json.load(f)
                
                self.model_version = state.get('model_version', '1.0.0')
                
                if state.get('last_training_time'):
                    self.last_training_time = datetime.fromisoformat(state['last_training_time'])
                
                self.performance_metrics.update(state.get('performance_metrics', {}))
                
                # Load learning history
                history_data = state.get('learning_history', [])
                self.learning_history = [
                    LearningMetrics(**h) for h in history_data
                ]
            
            # Load current model
            model_path = self.model_dir / f"gesture_model_{self.model_version}.h5"
            if model_path.exists():
                self.current_model = keras.models.load_model(model_path)
                
        except Exception as e:
            self.logger.error(f"Error loading model state: {e}")
    
    def get_learning_stats(self) -> Dict:
        """Get learning system statistics"""
        
        return {
            'model_version': self.model_version,
            'last_training_time': self.last_training_time.isoformat() if self.last_training_time else None,
            'new_training_samples': len(self.new_training_data),
            'min_samples_required': self.min_samples_for_training,
            'performance_metrics': self.performance_metrics,
            'recent_improvements': [
                {
                    'improvement': m.improvement,
                    'accuracy_after': m.accuracy_after,
                    'training_samples': m.training_samples,
                    'timestamp': m.timestamp
                }
                for m in self.learning_history[-5:]  # Last 5 learning sessions
            ],
            'ready_for_learning': self._should_trigger_learning(),
            'time_until_next_check': self._time_since_last_training()
        }

# Global continuous learning system
continuous_learner = ContinuousLearningSystem()