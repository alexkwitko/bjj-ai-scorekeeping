# MASTER TODO LIST - BJJ AI SCORING SYSTEM
## From Analysis to Working System

### ✅ COMPLETED
- [x] Created REAL training pipeline that actually works
- [x] Trained model from your 43 labeled gestures (9 gesture types)
- [x] Saved actual .pkl model files (301KB model)
- [x] Built real video scorer that uses trained model

### 🔴 CRITICAL PATH TO WORKING SYSTEM

## PHASE 1: FIX CORE DETECTION (Day 1)
- [ ] **1.1 Fix Detection Test Page**
  - [ ] Connect to REAL trained model (not fake detection)
  - [ ] Fix arm side detection (currently flipped/broken)
  - [ ] Implement real bracelet/watch color detection
  - [ ] Add referee identification (stripe detection)
  - [ ] Test with webcam showing real gestures

- [ ] **1.2 Fix Fighter Identification**
  - [ ] Detect gi colors (white vs blue/black)
  - [ ] Track fighter positions (left vs right of frame)
  - [ ] Map referee arm direction to correct fighter
  - [ ] Handle camera angle changes

## PHASE 2: MAKE VIDEO SCORING WORK (Day 1-2)
- [ ] **2.1 Fix Video Simulation Page**
  - [ ] Connect to real_video_scorer.py
  - [ ] Process YouTube URLs in real-time
  - [ ] Display live scoring updates
  - [ ] Show gesture timeline with confidence
  - [ ] Add fighter selection UI

- [ ] **2.2 Implement IBJJF Scoring Rules**
  - [ ] Map gestures to correct fighter based on arm
  - [ ] Handle penalty escalation (1st→2nd→3rd→DQ)
  - [ ] Track advantages separately
  - [ ] Implement match timer
  - [ ] Add submission detection

## PHASE 3: FIX DATA PIPELINE (Day 2)
- [ ] **3.1 Fix YouTube Auto-Labeling**
  - [ ] Fix MoviePy/OpenCV video processing
  - [ ] Use trained model for auto-detection
  - [ ] Add confidence thresholds
  - [ ] Create review interface for corrections
  - [ ] Save to training dataset

- [ ] **3.2 Fix Saved Clips Viewer**
  - [ ] List all videos in downloads folder
  - [ ] Make videos clickable to play
  - [ ] Show associated labels on timeline
  - [ ] Add clip extraction functionality
  - [ ] Export training data

## PHASE 4: AUTOMATED TRAINING (Day 3)
- [ ] **4.1 Create Nightly Training Script**
  ```python
  nightly_trainer.py:
  - Download new YouTube videos
  - Run auto-labeling
  - Filter high-confidence detections
  - Retrain model
  - Save new version
  - Generate report
  ```

- [ ] **4.2 Implement Scheduler**
  - [ ] Create cron job / Task Scheduler setup
  - [ ] Add lock file to prevent overlaps
  - [ ] Implement progress tracking
  - [ ] Add error recovery
  - [ ] Send completion notifications

- [ ] **4.3 YouTube Discovery**
  - [ ] Search IBJJF channels
  - [ ] Filter for referee footage
  - [ ] Avoid duplicate downloads
  - [ ] Track processed videos
  - [ ] Implement rate limiting

## PHASE 5: MODEL IMPROVEMENT (Day 3-4)
- [ ] **5.1 Expand Training Data**
  - [ ] Label more gesture types (18 IBJJF gestures)
  - [ ] Add more video samples
  - [ ] Include different angles/lighting
  - [ ] Balance class distribution
  - [ ] Add data augmentation

- [ ] **5.2 Improve Model Architecture**
  - [ ] Try CNN for image classification
  - [ ] Add temporal modeling (LSTM/GRU)
  - [ ] Implement ensemble methods
  - [ ] Add confidence calibration
  - [ ] Cross-validation setup

## PHASE 6: MONITORING & QUALITY (Day 4)
- [ ] **6.1 Fix Model Quality Page**
  - [ ] Show REAL accuracy metrics
  - [ ] Display confusion matrix
  - [ ] List all gesture classes with performance
  - [ ] Show training history
  - [ ] Add performance trends

- [ ] **6.2 Create Progress Dashboard**
  - [ ] Show videos processed
  - [ ] Display labeling progress
  - [ ] Track model improvements
  - [ ] Show system health
  - [ ] Add error logs

## PHASE 7: PRODUCTION READY (Day 5)
- [ ] **7.1 Error Handling**
  - [ ] Handle missing videos gracefully
  - [ ] Recover from API failures
  - [ ] Add retry logic
  - [ ] Implement circuit breakers
  - [ ] Add comprehensive logging

- [ ] **7.2 Performance Optimization**
  - [ ] Optimize frame processing
  - [ ] Add caching layer
  - [ ] Implement batch processing
  - [ ] GPU acceleration setup
  - [ ] Memory management

- [ ] **7.3 User Experience**
  - [ ] Add loading indicators
  - [ ] Show real-time feedback
  - [ ] Improve error messages
  - [ ] Add help documentation
  - [ ] Create setup wizard

## IMPLEMENTATION ORDER (PRIORITY)

### TODAY (Immediate)
1. Fix Detection Test with real model ← **START HERE**
2. Fix Video Simulation to use real scorer
3. Test YouTube video → gesture → score pipeline

### TOMORROW
4. Fix auto-labeling for more training data
5. Create nightly training script
6. Setup scheduler

### THIS WEEK
7. Improve model with more data
8. Add all 18 IBJJF gestures
9. Fix all UI pages to show real data
10. Production hardening

## SUCCESS METRICS
- [ ] Can process any BJJ YouTube URL
- [ ] Detects all 18 IBJJF referee gestures
- [ ] Correctly assigns points to fighters
- [ ] Runs automated training nightly
- [ ] Model improves over time
- [ ] >80% accuracy on test videos

## QUICK WINS (Do First)
1. **Hook up real model to Detection Test** (30 min)
2. **Connect Video Simulation to scorer** (1 hour)
3. **Fix saved clips to show videos** (30 min)
4. **Add "Run Training Now" button** (30 min)

## COMMAND TO START
```bash
# First quick win - fix detection test
python3 fix_detection_with_real_model.py

# Then test video scoring
python3 real_video_scorer.py

# Then setup nightly training
python3 setup_nightly_training.py
```

## THE BOTTOM LINE
**Current State:** We have a trained model but nothing uses it
**Goal State:** Full automated BJJ scoring system
**Time to MVP:** 2-3 days of focused work
**Time to Production:** 5-7 days total