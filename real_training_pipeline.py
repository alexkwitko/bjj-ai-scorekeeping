#!/usr/bin/env python3
"""
REAL Training Pipeline for BJJ Gesture Recognition
This actually trains a model from your labeled data!
"""

import json
import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealBJJTrainingPipeline:
    """
    ACTUAL training pipeline that:
    1. Loads your labeled data
    2. Extracts real features
    3. Trains a real model
    4. Saves it for real use
    """
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.5
        )
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            min_detection_confidence=0.5
        )
        
        self.scaler = StandardScaler()
        self.model = None
        self.label_map = {}
        self.reverse_label_map = {}
        
        # Paths
        self.labels_dir = Path('static/labels')
        self.videos_dir = Path('static/downloads')
        self.models_dir = Path('models')
        self.models_dir.mkdir(exist_ok=True)
        
        # Training data
        self.features = []
        self.labels = []
        
    def load_all_labels(self) -> List[Dict]:
        """Load all label JSON files"""
        all_labels = []
        label_files = list(self.labels_dir.glob('*.json'))
        
        logger.info(f"Found {len(label_files)} label files")
        
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    data = json.load(f)
                    all_labels.append(data)
                    logger.info(f"Loaded {len(data.get('labels', []))} labels from {label_file.name}")
            except Exception as e:
                logger.error(f"Error loading {label_file}: {e}")
        
        return all_labels
    
    def extract_features_from_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Extract MediaPipe features from a single frame"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands
            hand_results = self.hands.process(rgb_frame)
            
            features = []
            
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    # Extract 21 landmarks x 3 coordinates = 63 features
                    for landmark in hand_landmarks.landmark:
                        features.extend([landmark.x, landmark.y, landmark.z])
                    
                    # Add hand geometry features
                    features.extend(self.calculate_hand_features(hand_landmarks))
                    
                    break  # Use first hand for now
            else:
                return None  # No hand detected
            
            return np.array(features)
            
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return None
    
    def calculate_hand_features(self, hand_landmarks) -> List[float]:
        """Calculate additional hand geometry features"""
        features = []
        landmarks = hand_landmarks.landmark
        
        # Finger angles and distances
        finger_tips = [4, 8, 12, 16, 20]  # Thumb to pinky tips
        finger_bases = [2, 5, 9, 13, 17]
        
        for tip, base in zip(finger_tips, finger_bases):
            # Distance from tip to base (finger extension)
            distance = np.sqrt(
                (landmarks[tip].x - landmarks[base].x)**2 +
                (landmarks[tip].y - landmarks[base].y)**2
            )
            features.append(distance)
            
            # Vertical position difference (finger up/down)
            y_diff = landmarks[base].y - landmarks[tip].y  # Positive = finger up
            features.append(y_diff)
        
        # Hand orientation (wrist to middle finger)
        wrist = landmarks[0]
        middle_base = landmarks[9]
        angle = np.arctan2(
            middle_base.y - wrist.y,
            middle_base.x - wrist.x
        )
        features.append(angle)
        
        # Hand openness (average finger extension)
        avg_extension = np.mean(features[::2])  # Every other feature is distance
        features.append(avg_extension)
        
        return features
    
    def prepare_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Convert labeled videos into training dataset"""
        logger.info("Preparing training data...")
        
        all_label_data = self.load_all_labels()
        
        if not all_label_data:
            raise ValueError("No labeled data found!")
        
        # Process each labeled video
        for label_data in all_label_data:
            video_filename = label_data.get('video', {}).get('filename')
            if not video_filename:
                continue
            
            video_path = self.videos_dir / video_filename
            if not video_path.exists():
                logger.warning(f"Video not found: {video_path}")
                continue
            
            logger.info(f"Processing video: {video_filename}")
            
            # Open video
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            # Process each label
            for label in label_data.get('labels', []):
                timestamp = label.get('time', 0)
                gesture = label.get('gesture', 'unknown')
                
                # Seek to timestamp
                frame_number = int(timestamp * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                
                # Extract frames around the timestamp (for robustness)
                for offset in [-5, -2, 0, 2, 5]:  # Sample multiple frames
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number + offset))
                    ret, frame = cap.read()
                    
                    if ret:
                        features = self.extract_features_from_frame(frame)
                        if features is not None:
                            self.features.append(features)
                            self.labels.append(gesture)
                            logger.debug(f"Added sample for gesture: {gesture}")
            
            cap.release()
        
        if not self.features:
            raise ValueError("No features extracted from videos!")
        
        logger.info(f"Extracted {len(self.features)} training samples")
        
        # Create label mapping
        unique_labels = list(set(self.labels))
        self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        self.reverse_label_map = {idx: label for label, idx in self.label_map.items()}
        
        # Convert to numpy arrays
        X = np.array(self.features)
        y = np.array([self.label_map[label] for label in self.labels])
        
        return X, y
    
    def train_model(self) -> Dict:
        """Train the actual model"""
        logger.info("Starting model training...")
        
        # Prepare data
        X, y = self.prepare_training_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest model (robust and works well with small datasets)
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        )
        
        logger.info("Training Random Forest model...")
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        logger.info(f"Training accuracy: {train_score:.2%}")
        logger.info(f"Testing accuracy: {test_score:.2%}")
        
        # Detailed evaluation
        y_pred = self.model.predict(X_test_scaled)
        
        # Classification report
        report = classification_report(
            y_test, y_pred,
            target_names=[self.reverse_label_map[i] for i in sorted(set(y_test))],
            output_dict=True
        )
        
        # Print report
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        for gesture, metrics in report.items():
            if isinstance(metrics, dict):
                print(f"\n{gesture}:")
                print(f"  Precision: {metrics.get('precision', 0):.2%}")
                print(f"  Recall: {metrics.get('recall', 0):.2%}")
                print(f"  F1-Score: {metrics.get('f1-score', 0):.2%}")
                print(f"  Samples: {metrics.get('support', 0)}")
        
        return {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'num_samples': len(X),
            'num_features': X.shape[1],
            'num_classes': len(self.label_map),
            'classes': list(self.label_map.keys()),
            'report': report
        }
    
    def save_model(self) -> str:
        """Save the trained model and scaler"""
        if self.model is None:
            raise ValueError("No model to save! Train first.")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model
        model_path = self.models_dir / f"bjj_gesture_model_{timestamp}.pkl"
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved: {model_path}")
        
        # Save scaler
        scaler_path = self.models_dir / f"bjj_gesture_scaler_{timestamp}.pkl"
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"Scaler saved: {scaler_path}")
        
        # Save label mapping
        labels_path = self.models_dir / f"bjj_gesture_labels_{timestamp}.json"
        with open(labels_path, 'w') as f:
            json.dump({
                'label_map': self.label_map,
                'reverse_label_map': self.reverse_label_map,
                'timestamp': timestamp,
                'num_samples': len(self.features),
                'num_classes': len(self.label_map)
            }, f, indent=2)
        logger.info(f"Labels saved: {labels_path}")
        
        # Create symlinks to latest
        for file_path, link_name in [
            (model_path, 'bjj_gesture_model_latest.pkl'),
            (scaler_path, 'bjj_gesture_scaler_latest.pkl'),
            (labels_path, 'bjj_gesture_labels_latest.json')
        ]:
            link_path = self.models_dir / link_name
            if link_path.exists():
                link_path.unlink()
            link_path.symlink_to(file_path.name)
        
        return str(model_path)
    
    def load_latest_model(self) -> bool:
        """Load the latest trained model"""
        try:
            model_path = self.models_dir / 'bjj_gesture_model_latest.pkl'
            scaler_path = self.models_dir / 'bjj_gesture_scaler_latest.pkl'
            labels_path = self.models_dir / 'bjj_gesture_labels_latest.json'
            
            if not all(p.exists() for p in [model_path, scaler_path, labels_path]):
                logger.warning("No trained model found")
                return False
            
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            
            with open(labels_path, 'r') as f:
                label_data = json.load(f)
                self.label_map = label_data['label_map']
                self.reverse_label_map = {int(k): v for k, v in label_data['reverse_label_map'].items()}
            
            logger.info("Model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def predict_gesture(self, frame: np.ndarray) -> Tuple[str, float]:
        """Predict gesture from a frame using the trained model"""
        if self.model is None:
            if not self.load_latest_model():
                return "no_model", 0.0
        
        features = self.extract_features_from_frame(frame)
        if features is None:
            return "no_hand", 0.0
        
        try:
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Predict
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            confidence = float(np.max(probabilities))
            
            gesture = self.reverse_label_map.get(prediction, "unknown")
            
            return gesture, confidence
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return "error", 0.0


def main():
    """Run the training pipeline"""
    print("\n" + "="*60)
    print("BJJ GESTURE RECOGNITION - REAL TRAINING PIPELINE")
    print("="*60)
    
    pipeline = RealBJJTrainingPipeline()
    
    try:
        # Train model
        results = pipeline.train_model()
        
        print("\n" + "="*60)
        print("TRAINING RESULTS")
        print("="*60)
        print(f"✅ Training Accuracy: {results['train_accuracy']:.2%}")
        print(f"✅ Testing Accuracy: {results['test_accuracy']:.2%}")
        print(f"✅ Total Samples: {results['num_samples']}")
        print(f"✅ Number of Classes: {results['num_classes']}")
        print(f"✅ Gesture Types: {', '.join(results['classes'])}")
        
        # Save model
        model_path = pipeline.save_model()
        print(f"\n✅ Model saved to: {model_path}")
        
        print("\n🎉 TRAINING COMPLETE! You now have a REAL trained model!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    main()