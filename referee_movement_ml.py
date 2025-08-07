#!/usr/bin/env python3

import numpy as np
import json
import pickle
from pathlib import Path
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RefereeMovementML:
    def __init__(self):
        self.model_dir = Path("training_data/referee_ml_models")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'movement_magnitude',
            'movement_angle', 
            'movement_confidence',
            'frame_mean_intensity',
            'frame_std_intensity'
        ]
        
        self.label_names = {
            0: 'advantage',
            1: 'points', 
            2: 'penalty',
            3: 'match_end',
            4: 'unknown'
        }
        
        self.model_info = {
            'created': None,
            'accuracy': 0.0,
            'training_samples': 0,
            'feature_importance': {},
            'confusion_matrix': None,
            'model_type': 'RandomForest'
        }
    
    def load_training_data(self, data_file):
        """Load training data from IBJJF video analysis"""
        try:
            with open(data_file, 'r') as f:
                data = json.load(f)
            
            features = []
            labels = []
            
            for sample in data:
                features.append(sample['features'])
                labels.append(sample['label'])
            
            X = np.array(features)
            y = np.array(labels)
            
            logger.info(f"Loaded {len(X)} training samples with {len(self.feature_names)} features")
            return X, y
            
        except Exception as e:
            logger.error(f"Error loading training data: {e}")
            return None, None
    
    def preprocess_data(self, X, y):
        """Preprocess training data"""
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            logger.info(f"Training set: {len(X_train)} samples")
            logger.info(f"Test set: {len(X_test)} samples")
            
            return X_train_scaled, X_test_scaled, y_train, y_test
            
        except Exception as e:
            logger.error(f"Error preprocessing data: {e}")
            return None, None, None, None
    
    def train_model(self, X_train, y_train):
        """Train the referee movement classification model"""
        try:
            # Initialize Random Forest classifier
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            
            # Train model
            self.model.fit(X_train, y_train)
            
            logger.info("Model training completed")
            return True
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        try:
            # Make predictions
            y_pred = self.model.predict(X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            
            # Generate classification report
            report = classification_report(y_test, y_pred, target_names=list(self.label_names.values()))
            
            # Generate confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Get feature importance
            feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            
            # Update model info
            self.model_info.update({
                'accuracy': accuracy,
                'training_samples': len(X_test),
                'feature_importance': feature_importance,
                'confusion_matrix': cm.tolist(),
                'created': str(np.datetime64('now'))
            })
            
            logger.info(f"Model accuracy: {accuracy:.3f}")
            logger.info(f"Classification report:\n{report}")
            
            return accuracy, report, cm, feature_importance
            
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            return None, None, None, None
    
    def save_model(self, model_name="referee_movement_model"):
        """Save trained model and metadata"""
        try:
            # Save model
            model_file = self.model_dir / f"{model_name}.joblib"
            joblib.dump(self.model, model_file)
            
            # Save scaler
            scaler_file = self.model_dir / f"{model_name}_scaler.joblib"
            joblib.dump(self.scaler, scaler_file)
            
            # Save model info
            info_file = self.model_dir / f"{model_name}_info.json"
            with open(info_file, 'w') as f:
                json.dump(self.model_info, f, indent=2)
            
            logger.info(f"Model saved to {model_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False
    
    def load_model(self, model_name="referee_movement_model"):
        """Load trained model"""
        try:
            # Load model
            model_file = self.model_dir / f"{model_name}.joblib"
            self.model = joblib.load(model_file)
            
            # Load scaler
            scaler_file = self.model_dir / f"{model_name}_scaler.joblib"
            self.scaler = joblib.load(scaler_file)
            
            # Load model info
            info_file = self.model_dir / f"{model_name}_info.json"
            with open(info_file, 'r') as f:
                self.model_info = json.load(f)
            
            logger.info(f"Model loaded from {model_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def predict_movement(self, features):
        """Predict score type from movement features"""
        try:
            if self.model is None:
                logger.error("Model not loaded")
                return None
            
            # Reshape features if needed
            if len(features.shape) == 1:
                features = features.reshape(1, -1)
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Make prediction
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            result = {
                'predicted_score_type': self.label_names[prediction],
                'confidence': float(max(probabilities)),
                'probabilities': dict(zip(self.label_names.values(), probabilities.tolist()))
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            return None
    
    def analyze_movement_sequence(self, movement_sequence):
        """Analyze a sequence of movements to predict scoring patterns"""
        try:
            predictions = []
            
            for movement in movement_sequence:
                features = [
                    movement.get('magnitude', 0),
                    movement.get('angle', 0),
                    movement.get('confidence', 0),
                    movement.get('frame_mean_intensity', 0),
                    movement.get('frame_std_intensity', 0)
                ]
                
                prediction = self.predict_movement(features)
                if prediction:
                    prediction['timestamp'] = movement.get('timestamp', 0)
                    predictions.append(prediction)
            
            # Analyze patterns in predictions
            pattern_analysis = self.analyze_prediction_patterns(predictions)
            
            return {
                'predictions': predictions,
                'pattern_analysis': pattern_analysis
            }
            
        except Exception as e:
            logger.error(f"Error analyzing movement sequence: {e}")
            return None
    
    def analyze_prediction_patterns(self, predictions):
        """Analyze patterns in movement predictions"""
        try:
            if not predictions:
                return {}
            
            # Count predictions by type
            score_counts = {}
            for pred in predictions:
                score_type = pred['predicted_score_type']
                score_counts[score_type] = score_counts.get(score_type, 0) + 1
            
            # Calculate average confidence
            avg_confidence = np.mean([p['confidence'] for p in predictions])
            
            # Find most common prediction
            most_common = max(score_counts.items(), key=lambda x: x[1]) if score_counts else None
            
            # Analyze timing patterns
            timestamps = [p['timestamp'] for p in predictions if 'timestamp' in p]
            time_intervals = []
            if len(timestamps) > 1:
                timestamps.sort()
                time_intervals = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
            
            return {
                'score_distribution': score_counts,
                'average_confidence': avg_confidence,
                'most_common_prediction': most_common,
                'total_movements': len(predictions),
                'time_intervals': time_intervals,
                'avg_time_interval': np.mean(time_intervals) if time_intervals else 0
            }
            
        except Exception as e:
            logger.error(f"Error analyzing prediction patterns: {e}")
            return {}
    
    def generate_visualizations(self, X_test, y_test, y_pred):
        """Generate visualization of model performance"""
        try:
            # Create plots directory
            plots_dir = self.model_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            
            # 1. Confusion Matrix
            plt.figure(figsize=(10, 8))
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=list(self.label_names.values()),
                       yticklabels=list(self.label_names.values()))
            plt.title('Confusion Matrix - Referee Movement Classification')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(plots_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Feature Importance
            plt.figure(figsize=(12, 6))
            feature_importance = self.model_info['feature_importance']
            features = list(feature_importance.keys())
            importance = list(feature_importance.values())
            
            plt.barh(features, importance)
            plt.title('Feature Importance - Referee Movement Classification')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.savefig(plots_dir / "feature_importance.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 3. Accuracy by Score Type
            plt.figure(figsize=(10, 6))
            report = classification_report(y_test, y_pred, target_names=list(self.label_names.values()), output_dict=True)
            
            score_types = []
            accuracies = []
            
            for score_type in self.label_names.values():
                if score_type in report:
                    score_types.append(score_type)
                    accuracies.append(report[score_type]['precision'])
            
            plt.bar(score_types, accuracies)
            plt.title('Precision by Score Type')
            plt.ylabel('Precision')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(plots_dir / "precision_by_type.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Visualizations saved to {plots_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
            return False
    
    def cross_validate_model(self, X, y, cv=5):
        """Perform cross-validation"""
        try:
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Perform cross-validation
            cv_scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='accuracy')
            
            logger.info(f"Cross-validation scores: {cv_scores}")
            logger.info(f"Mean CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
            
            return cv_scores
            
        except Exception as e:
            logger.error(f"Error in cross-validation: {e}")
            return None
    
    def get_model_summary(self):
        """Get summary of model performance and characteristics"""
        try:
            summary = {
                'model_type': self.model_info['model_type'],
                'accuracy': self.model_info['accuracy'],
                'training_samples': self.model_info['training_samples'],
                'created': self.model_info['created'],
                'feature_importance': self.model_info['feature_importance'],
                'label_names': self.label_names,
                'feature_names': self.feature_names
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error getting model summary: {e}")
            return None

# Example usage
if __name__ == "__main__":
    ml_model = RefereeMovementML()
    
    # Load training data
    training_file = "training_data/ibjjf_analysis/training_data.json"
    X, y = ml_model.load_training_data(training_file)
    
    if X is not None and y is not None:
        # Preprocess data
        X_train, X_test, y_train, y_test = ml_model.preprocess_data(X, y)
        
        if X_train is not None:
            # Train model
            if ml_model.train_model(X_train, y_train):
                # Evaluate model
                accuracy, report, cm, feature_importance = ml_model.evaluate_model(X_test, y_test)
                
                if accuracy is not None:
                    # Save model
                    ml_model.save_model()
                    
                    # Generate visualizations
                    y_pred = ml_model.model.predict(X_test)
                    ml_model.generate_visualizations(X_test, y_test, y_pred)
                    
                    # Cross-validation
                    ml_model.cross_validate_model(X, y)
                    
                    print("Model training and evaluation completed successfully!")
                    print(f"Model accuracy: {accuracy:.3f}") 