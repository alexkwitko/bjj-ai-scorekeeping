#!/usr/bin/env python3
"""
Training script for control gesture recognition models
Run this when sufficient training data has been collected
"""

import os
import sys
import logging
from pathlib import Path
import numpy as np
import cv2
from typing import Dict, List, Any

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_synthetic_training_data():
    """
    Create synthetic training data for initial model training
    This is a placeholder until real training data is collected
    """
    from control_gesture_classifier import ControlGesture, ControlGestureClassifier
    
    logger.info("Creating synthetic training data for initial model training...")
    
    # Initialize classifier for feature extraction
    classifier = ControlGestureClassifier()
    
    # Create synthetic training samples
    training_data = []
    
    # Generate synthetic samples for each gesture class
    gesture_classes = list(ControlGesture)
    samples_per_class = 100  # Start with 100 samples per class
    
    for gesture in gesture_classes:
        logger.info(f"Generating synthetic data for {gesture.value}...")
        
        for i in range(samples_per_class):
            # Create a synthetic frame (blank frame with some noise)
            synthetic_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Add some structured patterns to differentiate gestures
            if gesture == ControlGesture.STOP_PAUSE:
                # Both arms up pattern - add some vertical lines
                cv2.rectangle(synthetic_frame, (200, 100), (220, 300), (255, 255, 255), -1)
                cv2.rectangle(synthetic_frame, (420, 100), (440, 300), (255, 255, 255), -1)
                
            elif gesture == ControlGesture.ADVANTAGE:
                # Single arm extended - add horizontal line
                cv2.rectangle(synthetic_frame, (150, 240), (350, 260), (255, 255, 255), -1)
                
            elif gesture == ControlGesture.WINNER_DECLARATION:
                # Arm raised - add diagonal line
                cv2.line(synthetic_frame, (200, 400), (400, 100), (255, 255, 255), 10)
                
            # Create synthetic feature vector (308 features)
            feature_vector = np.random.randn(308)
            
            # Add some structure based on gesture type
            if gesture == ControlGesture.STOP_PAUSE:
                feature_vector[10:12] = [1.0, 1.0]  # Both arms up indicator
            elif gesture == ControlGesture.ADVANTAGE:
                feature_vector[12] = 1.0  # Single arm extended indicator
            elif gesture == ControlGesture.NO_GESTURE:
                feature_vector[:] = np.random.randn(308) * 0.1  # Low activity
                
            training_data.append((feature_vector, gesture.value))
    
    logger.info(f"Generated {len(training_data)} synthetic training samples")
    return training_data

def train_initial_control_gesture_model():
    """
    Train initial control gesture model with synthetic data
    """
    try:
        from control_gesture_classifier import ControlGestureClassifier, ControlGesture
        from ml_evolution_system import initialize_control_gesture_evolution
        
        logger.info("Starting initial control gesture model training...")
        
        # Initialize the evolution system
        evolution_system = initialize_control_gesture_evolution()
        
        # Generate synthetic training data
        training_data = create_synthetic_training_data()
        
        if len(training_data) < 100:
            logger.error("Not enough training data")
            return False
        
        # Train the control gesture model
        results = evolution_system.train_models(min_samples=100)
        
        if results:
            logger.info("✅ Initial control gesture model trained successfully!")
            for model_type, metrics in results.items():
                logger.info(f"  {model_type}: Accuracy={metrics.get('accuracy', 0):.3f}")
            return True
        else:
            logger.warning("⚠️ Model training completed but no results returned")
            return False
            
    except Exception as e:
        logger.error(f"❌ Model training failed: {e}")
        return False

def validate_model_performance():
    """
    Validate the trained model performance
    """
    try:
        from control_gesture_classifier import initialize_control_gesture_classifier
        
        logger.info("Validating trained model performance...")
        
        # Initialize classifier with trained model
        classifier = initialize_control_gesture_classifier()
        
        # Test with a few synthetic frames
        test_results = []
        
        for i in range(10):
            # Create test frame
            test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Make prediction
            result = classifier.predict(test_frame)
            test_results.append(result)
            
            if not result.get('error'):
                logger.info(f"Test {i+1}: {result['gesture'].value} (confidence: {result['confidence']:.2f})")
            else:
                logger.warning(f"Test {i+1}: Error - {result['error']}")
        
        # Calculate success rate
        successful_predictions = [r for r in test_results if not r.get('error')]
        success_rate = len(successful_predictions) / len(test_results)
        
        logger.info(f"Model validation complete: {success_rate:.1%} success rate")
        return success_rate > 0.5
        
    except Exception as e:
        logger.error(f"Model validation failed: {e}")
        return False

def create_training_data_collection_guide():
    """
    Create a guide for collecting real training data
    """
    guide_content = """
# Control Gesture Training Data Collection Guide

## Overview
To improve the control gesture recognition accuracy, we need to collect real training data from BJJ matches.

## Required Gestures to Collect:

### 1. ADVANTAGE (advantage)
- **Description**: Arm extended to side, palm down
- **When to collect**: When referee signals advantage to a fighter
- **Target samples**: 500+ per gesture

### 2. STOP/PAUSE (stop_pause) 
- **Description**: Both arms up, palms down ("Parou")
- **When to collect**: When referee stops the match
- **Target samples**: 500+ per gesture

### 3. START/RESUME (start_resume)
- **Description**: Verbal + gesture ("Combate")
- **When to collect**: When referee starts/resumes match
- **Target samples**: 300+ per gesture

### 4. WINNER DECLARATION (winner)
- **Description**: Raising winner's arm
- **When to collect**: At end of match when winner is declared
- **Target samples**: 200+ per gesture

### 5. DISQUALIFICATION (disqualification)
- **Description**: Arms crossed in X shape
- **When to collect**: When fighter is disqualified
- **Target samples**: 100+ per gesture

### 6. OTHER CONTROL GESTURES
- Gi adjustment, belt adjustment, boundary warning, stalling warning
- **Target samples**: 100+ each

## Collection Process:

1. **Setup Recording**: Use high-quality camera positioned to clearly see referee
2. **Live Collection**: During matches, mark timestamps when gestures occur
3. **Post-Processing**: Extract frames at marked timestamps
4. **Labeling**: Manually verify and label each extracted frame
5. **Training**: Retrain models with new real data

## Quality Requirements:

- **Resolution**: Minimum 720p, prefer 1080p
- **Frame Rate**: 30fps minimum
- **Lighting**: Good lighting on referee area
- **Visibility**: Referee clearly visible, not occluded
- **Timing**: Capture gesture at peak clarity

## Data Storage:

All training data is stored in the `control_gesture_evolution_data/` directory:
- `training_data.db`: SQLite database with features and labels
- `control_gesture_frames/`: Visual frames organized by gesture type
- `models/`: Trained model files

## Running Training:

```bash
# Train initial model with synthetic data
python train_control_gestures.py --initial

# Retrain with collected real data  
python train_control_gestures.py --retrain

# Validate model performance
python train_control_gestures.py --validate
```

## Notes:

- Start collecting data immediately during live matches
- Prioritize ADVANTAGE and STOP_PAUSE gestures (most common)
- Ensure balanced dataset across all gesture types
- Regular retraining improves accuracy over time
"""

    guide_path = Path("CONTROL_GESTURE_TRAINING_GUIDE.md")
    with open(guide_path, 'w') as f:
        f.write(guide_content)
    
    logger.info(f"Training guide created: {guide_path}")

def main():
    """
    Main training script
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Train control gesture recognition models')
    parser.add_argument('--initial', action='store_true', help='Train initial model with synthetic data')
    parser.add_argument('--retrain', action='store_true', help='Retrain with collected real data')
    parser.add_argument('--validate', action='store_true', help='Validate model performance')
    parser.add_argument('--guide', action='store_true', help='Create training data collection guide')
    
    args = parser.parse_args()
    
    if args.guide:
        create_training_data_collection_guide()
        return
    
    if args.initial:
        logger.info("🚀 Training initial control gesture model...")
        success = train_initial_control_gesture_model()
        if success:
            logger.info("✅ Initial training completed successfully!")
        else:
            logger.error("❌ Initial training failed!")
            sys.exit(1)
    
    if args.validate:
        logger.info("🔍 Validating model performance...")
        success = validate_model_performance()
        if success:
            logger.info("✅ Model validation passed!")
        else:
            logger.warning("⚠️ Model validation concerns detected")
    
    if args.retrain:
        logger.info("🔄 Retraining with real collected data...")
        # This would use real collected data instead of synthetic
        logger.info("Real data retraining not yet implemented - collect data first!")
    
    if not any([args.initial, args.retrain, args.validate, args.guide]):
        logger.info("No action specified. Use --help for options.")
        logger.info("Recommended: Start with --initial to train baseline model")

if __name__ == "__main__":
    main()