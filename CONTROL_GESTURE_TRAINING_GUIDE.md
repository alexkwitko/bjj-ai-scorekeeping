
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
