#!/usr/bin/env python3
"""
COMPLETE GitHub Issues for BJJ AI Scorekeeping System
Every single task needed to make this a real working application
"""

import json
from datetime import datetime

# COMPLETE list of ALL issues needed
ALL_ISSUES = [
    # ==========================================
    # PHASE 0: CRITICAL FIXES (SYSTEM BROKEN)
    # ==========================================
    {
        "title": "[P0] Fix Detection Test - Connect to REAL trained model",
        "body": """## Description
Detection Test page uses fake detection. Connect to our real trained model.

## Current State
- ❌ Returns hardcoded values
- ❌ Doesn't use trained model

## Tasks
- [ ] Load models/bjj_gesture_model_latest.pkl
- [ ] Connect to real_training_pipeline.py
- [ ] Update detection_endpoint.py
- [ ] Test with webcam

## Acceptance Criteria
- Real predictions shown
- Confidence scores displayed
- All 9 trained gestures work

## Test Case
```python
def test_real_model_detection():
    result = detect_gesture(test_frame)
    assert result['gesture'] in trained_gestures
    assert 0 < result['confidence'] < 1
```""",
        "labels": ["P0-critical", "detection", "bug"],
        "priority": 0
    },
    {
        "title": "[P0] Fix Video Simulation - Connect to real scorer",
        "body": """## Description
Video Simulation exists but doesn't score. Connect to real_video_scorer.py.

## Tasks
- [ ] Connect frontend to real_video_scorer.py
- [ ] Add route in app.py
- [ ] Process video frames
- [ ] Display real scores

## Acceptance Criteria
- YouTube videos process
- Real-time scoring shown
- Timeline displays gestures

## Test Case
```python
def test_video_scoring():
    result = score_video(youtube_url)
    assert result['gestures_detected'] > 0
    assert result['final_score'] is not None
```""",
        "labels": ["P0-critical", "scoring", "bug"],
        "priority": 0
    },
    {
        "title": "[P0] Fix Saved Clips Viewer - List and play videos",
        "body": """## Description
Saved Clips Viewer is empty. Show actual videos.

## Tasks
- [ ] List videos from static/downloads/
- [ ] Make videos clickable
- [ ] Load video in player
- [ ] Show labels on timeline

## Acceptance Criteria
- All videos listed
- Click to play works
- Timeline shows labels

## Test Case
```python
def test_saved_clips():
    videos = get_saved_videos()
    assert len(videos) > 0
    assert videos[0]['path'].endswith('.mp4')
```""",
        "labels": ["P0-critical", "ui", "bug"],
        "priority": 0
    },
    {
        "title": "[P0] Show manual labeling work in UI",
        "body": """## Description
User's 43 labels are saved but not visible.

## Tasks
- [ ] Load JSON labels from static/labels/
- [ ] Display in UI
- [ ] Show counts and statistics
- [ ] Add export function

## Acceptance Criteria
- Labels visible in UI
- Statistics shown
- Can export data

## Test Case
```python
def test_labels_visible():
    labels = load_user_labels()
    assert len(labels) == 43
    assert ui_displays_labels() == True
```""",
        "labels": ["P0-critical", "ui", "bug"],
        "priority": 0
    },

    # ==========================================
    # PHASE 1: CORE DETECTION FIXES
    # ==========================================
    {
        "title": "[P1] Fix arm side detection - Currently flipped",
        "body": """## Description
Left/right arm detection is reversed and unreliable.

## Tasks
- [ ] Fix camera flip logic
- [ ] Improve confidence calculation
- [ ] Add visual indicators
- [ ] Test with both arms

## Acceptance Criteria
- Left hand detected as left
- Right hand detected as right
- >90% accuracy

## Test Case
```python
def test_arm_detection():
    assert detect_arm(left_frame) == 'left'
    assert detect_arm(right_frame) == 'right'
```""",
        "labels": ["P1-high", "detection", "bug"],
        "priority": 1
    },
    {
        "title": "[P1] Implement real bracelet/watch detection",
        "body": """## Description
Bracelet detection returns random values.

## Tasks
- [ ] Implement color detection on wrist
- [ ] Detect yellow/green bracelets
- [ ] Detect watch presence
- [ ] Add confidence scoring

## Acceptance Criteria
- Detects bracelet colors
- Identifies watch
- >80% accuracy

## Test Case
```python
def test_bracelet():
    result = detect_bracelet(frame_with_yellow)
    assert result['color'] == 'yellow'
    assert result['confidence'] > 0.8
```""",
        "labels": ["P1-high", "detection", "feature"],
        "priority": 1
    },
    {
        "title": "[P1] Add fighter identification by gi color",
        "body": """## Description
Need to identify fighters by gi color.

## Tasks
- [ ] Detect white vs blue gi
- [ ] Track fighter positions
- [ ] Map to left/right side
- [ ] Handle movement

## Acceptance Criteria
- Identifies gi colors
- Tracks positions
- Maps correctly to scoring

## Test Case
```python
def test_fighter_id():
    fighters = identify_fighters(frame)
    assert fighters['left']['gi'] in ['white', 'blue']
    assert fighters['right']['gi'] in ['white', 'blue']
```""",
        "labels": ["P1-high", "detection", "feature"],
        "priority": 1
    },
    {
        "title": "[P1] Fix referee identification",
        "body": """## Description
Need to identify referee vs fighters.

## Tasks
- [ ] Detect referee stripes
- [ ] Track referee position
- [ ] Ignore non-referee gestures
- [ ] Add confidence threshold

## Acceptance Criteria
- Identifies referee
- Ignores fighter hands
- >90% accuracy

## Test Case
```python
def test_referee_id():
    assert is_referee(referee_frame) == True
    assert is_referee(fighter_frame) == False
```""",
        "labels": ["P1-high", "detection", "feature"],
        "priority": 1
    },

    # ==========================================
    # PHASE 2: VIDEO PROCESSING
    # ==========================================
    {
        "title": "[P1] Fix YouTube download reliability",
        "body": """## Description
YouTube downloads timeout or fail.

## Tasks
- [ ] Add retry logic
- [ ] Handle different formats
- [ ] Add progress tracking
- [ ] Implement fallbacks

## Acceptance Criteria
- Downloads succeed 95%+
- Shows progress
- Handles errors gracefully

## Test Case
```python
def test_youtube_download():
    result = download_video(url)
    assert result['success'] == True
    assert os.path.exists(result['path'])
```""",
        "labels": ["P1-high", "video", "bug"],
        "priority": 1
    },
    {
        "title": "[P1] Process YouTube videos in real-time",
        "body": """## Description
Process videos frame by frame for scoring.

## Tasks
- [ ] Extract frames efficiently
- [ ] Process with model
- [ ] Update UI in real-time
- [ ] Handle long videos

## Acceptance Criteria
- Processes 5+ fps
- Shows live updates
- Handles 1hr+ videos

## Test Case
```python
def test_realtime_processing():
    start = time.time()
    process_video(video_path)
    fps = frames_processed / (time.time() - start)
    assert fps >= 5
```""",
        "labels": ["P1-high", "video", "feature"],
        "priority": 1
    },
    {
        "title": "[P1] Add video timeline with gesture markers",
        "body": """## Description
Show timeline with detected gestures.

## Tasks
- [ ] Create timeline UI component
- [ ] Mark gesture timestamps
- [ ] Color code by type
- [ ] Make clickable

## Acceptance Criteria
- Timeline shows all gestures
- Click jumps to timestamp
- Color coded by type

## Test Case
```python
def test_timeline():
    timeline = create_timeline(gestures)
    assert len(timeline.markers) == len(gestures)
    assert timeline.is_clickable == True
```""",
        "labels": ["P1-high", "ui", "feature"],
        "priority": 1
    },

    # ==========================================
    # PHASE 3: SCORING SYSTEM
    # ==========================================
    {
        "title": "[P1] Implement IBJJF scoring rules",
        "body": """## Description
Add complete IBJJF point system.

## Tasks
- [ ] 2, 3, 4 point gestures
- [ ] Advantages
- [ ] Penalty escalation
- [ ] Disqualification

## Rules
- 2 fingers = 2 points
- 3 fingers = 3 points  
- 4 fingers = 4 points
- Thumb up = advantage
- Penalties: warning → advantage → 2 points → DQ

## Test Case
```python
def test_scoring():
    apply_points(2, 'fighter_left')
    assert score['fighter_left'] == 2
```""",
        "labels": ["P1-high", "scoring", "feature"],
        "priority": 1
    },
    {
        "title": "[P1] Map referee arm to correct fighter",
        "body": """## Description
Determine which fighter gets points based on arm.

## Tasks
- [ ] Detect arm direction
- [ ] Map to fighter side
- [ ] Handle camera angles
- [ ] Add visual feedback

## Acceptance Criteria
- Correct fighter scored
- Visual confirmation
- >95% accuracy

## Test Case
```python
def test_fighter_mapping():
    gesture = detect_gesture_with_arm(frame)
    assert gesture['target_fighter'] in ['left', 'right']
```""",
        "labels": ["P1-high", "scoring", "feature"],
        "priority": 1
    },
    {
        "title": "[P1] Add match timer and state tracking",
        "body": """## Description
Track match time and state.

## Tasks
- [ ] Implement match timer
- [ ] Track match state (running/stopped)
- [ ] Handle resets
- [ ] Save match history

## Acceptance Criteria
- Timer accurate
- State tracked correctly
- History saved

## Test Case
```python
def test_match_state():
    start_match()
    assert match_state['is_running'] == True
    assert match_state['time'] > 0
```""",
        "labels": ["P1-high", "scoring", "feature"],
        "priority": 1
    },

    # ==========================================
    # PHASE 4: TRAINING PIPELINE
    # ==========================================
    {
        "title": "[P2] Fix YouTube auto-labeling with real model",
        "body": """## Description
Auto-labeling doesn't use trained model.

## Tasks
- [ ] Connect to real model
- [ ] Process video frames
- [ ] Generate labels
- [ ] Add confidence filter

## Acceptance Criteria
- Uses real model
- Generates accurate labels
- Filters low confidence

## Test Case
```python
def test_auto_label():
    labels = auto_label_video(video)
    assert all(l['confidence'] > 0.7 for l in labels)
```""",
        "labels": ["P2-medium", "training", "feature"],
        "priority": 2
    },
    {
        "title": "[P2] Create batch training data preparation",
        "body": """## Description
Prepare multiple videos for training.

## Tasks
- [ ] Batch process videos
- [ ] Extract frames at labels
- [ ] Create dataset
- [ ] Split train/test

## Acceptance Criteria
- Processes multiple videos
- Creates proper dataset
- Maintains quality

## Test Case
```python
def test_batch_prep():
    dataset = prepare_training_data(videos)
    assert len(dataset) > 100
    assert dataset.is_valid()
```""",
        "labels": ["P2-medium", "training", "feature"],
        "priority": 2
    },
    {
        "title": "[P2] Add model retraining pipeline",
        "body": """## Description
Retrain model with new data.

## Tasks
- [ ] Aggregate new labels
- [ ] Combine with existing data
- [ ] Train new model
- [ ] Validate improvement

## Acceptance Criteria
- Model improves
- No regression
- Saves new version

## Test Case
```python
def test_retraining():
    old_acc = model.accuracy
    retrain_model(new_data)
    assert model.accuracy >= old_acc
```""",
        "labels": ["P2-medium", "training", "feature"],
        "priority": 2
    },

    # ==========================================
    # PHASE 5: AUTOMATION
    # ==========================================
    {
        "title": "[P2] Create nightly training script",
        "body": """## Description
Automated training that runs nightly.

## Tasks
- [ ] Download new videos
- [ ] Process and label
- [ ] Retrain model
- [ ] Generate report

## Acceptance Criteria
- Runs unattended
- Improves model
- Sends report

## Test Case
```python
def test_nightly():
    result = run_nightly_training()
    assert result['success'] == True
    assert result['model_updated'] == True
```""",
        "labels": ["P2-medium", "automation", "feature"],
        "priority": 2
    },
    {
        "title": "[P2] Setup scheduler (cron/Task Scheduler)",
        "body": """## Description
Schedule automatic runs.

## Tasks
- [ ] Create cron job
- [ ] Add Windows Task Scheduler
- [ ] Configure schedule
- [ ] Add monitoring

## Acceptance Criteria
- Runs on schedule
- Configurable times
- Error recovery

## Test Case
```python
def test_scheduler():
    schedule = get_schedule()
    assert schedule['enabled'] == True
    assert schedule['next_run'] is not None
```""",
        "labels": ["P2-medium", "automation", "feature"],
        "priority": 2
    },
    {
        "title": "[P2] Implement YouTube channel monitoring",
        "body": """## Description
Monitor IBJJF channels for new videos.

## Tasks
- [ ] List target channels
- [ ] Check for new videos
- [ ] Filter relevant content
- [ ] Queue for processing

## Acceptance Criteria
- Finds new videos
- Filters correctly
- No duplicates

## Test Case
```python
def test_monitoring():
    new_videos = check_channels()
    assert all(v['is_new'] for v in new_videos)
```""",
        "labels": ["P2-medium", "automation", "feature"],
        "priority": 2
    },
    {
        "title": "[P2] Add training progress tracking",
        "body": """## Description
Track training progress over time.

## Tasks
- [ ] Log all training runs
- [ ] Track metrics
- [ ] Create visualizations
- [ ] Show trends

## Acceptance Criteria
- Complete history
- Clear visualizations
- Performance trends

## Test Case
```python
def test_progress():
    progress = get_training_progress()
    assert len(progress['history']) > 0
    assert progress['trend'] in ['improving', 'stable', 'declining']
```""",
        "labels": ["P2-medium", "monitoring", "feature"],
        "priority": 2
    },

    # ==========================================
    # PHASE 6: MODEL EXPANSION
    # ==========================================
    {
        "title": "[P3] Add all 18 IBJJF official gestures",
        "body": """## Description
Expand from 9 to 18 gestures.

## Missing Gestures
- fix_gi
- medical_timeout
- reset_position
- illegal_grip
- stalling
- out_of_bounds
- submission
- verbal_warning
- match_end

## Tasks
- [ ] Collect training data
- [ ] Label new gestures
- [ ] Retrain model
- [ ] Test accuracy

## Acceptance Criteria
- All 18 gestures work
- >80% accuracy each
- No regression

## Test Case
```python
def test_all_gestures():
    for gesture in ALL_18_GESTURES:
        acc = test_gesture_accuracy(gesture)
        assert acc > 0.8
```""",
        "labels": ["P3-low", "model", "enhancement"],
        "priority": 3
    },
    {
        "title": "[P3] Implement gesture sequences detection",
        "body": """## Description
Detect gesture sequences (e.g., penalty escalation).

## Tasks
- [ ] Track gesture history
- [ ] Detect patterns
- [ ] Validate sequences
- [ ] Add alerts

## Acceptance Criteria
- Detects sequences
- Validates rules
- Alerts on issues

## Test Case
```python
def test_sequences():
    sequence = detect_sequence(gesture_history)
    assert sequence['type'] == 'penalty_escalation'
```""",
        "labels": ["P3-low", "model", "enhancement"],
        "priority": 3
    },
    {
        "title": "[P3] Add multi-angle support",
        "body": """## Description
Handle different camera angles.

## Tasks
- [ ] Train on multiple angles
- [ ] Add angle detection
- [ ] Adjust processing
- [ ] Test robustness

## Acceptance Criteria
- Works from any angle
- Maintains accuracy
- Auto-adjusts

## Test Case
```python
def test_angles():
    for angle in ['front', 'side', 'elevated']:
        acc = test_from_angle(angle)
        assert acc > 0.75
```""",
        "labels": ["P3-low", "model", "enhancement"],
        "priority": 3
    },

    # ==========================================
    # PHASE 7: UI/UX IMPROVEMENTS
    # ==========================================
    {
        "title": "[P2] Fix Model Quality page - Show real metrics",
        "body": """## Description
Model Quality shows fake data.

## Tasks
- [ ] Load real model metrics
- [ ] Calculate accuracy
- [ ] Show confusion matrix
- [ ] Display per-gesture stats

## Acceptance Criteria
- Real metrics shown
- Updates automatically
- Clear visualizations

## Test Case
```python
def test_model_metrics():
    metrics = get_model_metrics()
    assert metrics['accuracy'] == actual_accuracy
    assert metrics['confusion_matrix'] is not None
```""",
        "labels": ["P2-medium", "ui", "bug"],
        "priority": 2
    },
    {
        "title": "[P2] Create match replay system",
        "body": """## Description
Replay matches with scoring overlay.

## Tasks
- [ ] Save match data
- [ ] Create replay UI
- [ ] Sync video with data
- [ ] Add controls

## Acceptance Criteria
- Smooth playback
- Accurate sync
- Full controls

## Test Case
```python
def test_replay():
    replay = load_match_replay(match_id)
    assert replay['video'] is not None
    assert replay['scoring_data'] is not None
```""",
        "labels": ["P2-medium", "ui", "feature"],
        "priority": 2
    },
    {
        "title": "[P2] Add real-time confidence indicators",
        "body": """## Description
Show detection confidence in UI.

## Tasks
- [ ] Add confidence bars
- [ ] Color code by level
- [ ] Show warnings
- [ ] Add threshold settings

## Acceptance Criteria
- Clear indicators
- Real-time updates
- User configurable

## Test Case
```python
def test_confidence_ui():
    ui = render_confidence(0.85)
    assert ui['color'] == 'green'
    assert ui['shows_percentage'] == True
```""",
        "labels": ["P2-medium", "ui", "feature"],
        "priority": 2
    },
    {
        "title": "[P3] Create admin dashboard",
        "body": """## Description
Dashboard for system management.

## Tasks
- [ ] System status panel
- [ ] Training controls
- [ ] Model management
- [ ] User settings

## Acceptance Criteria
- All controls work
- Real-time status
- Secure access

## Test Case
```python
def test_admin():
    dashboard = load_admin_dashboard()
    assert dashboard['status'] == 'operational'
    assert dashboard['can_trigger_training'] == True
```""",
        "labels": ["P3-low", "ui", "feature"],
        "priority": 3
    },

    # ==========================================
    # PHASE 8: PERFORMANCE & RELIABILITY
    # ==========================================
    {
        "title": "[P3] Optimize frame processing speed",
        "body": """## Description
Improve processing performance.

## Tasks
- [ ] Profile bottlenecks
- [ ] Optimize algorithms
- [ ] Add caching
- [ ] Use GPU if available

## Acceptance Criteria
- >10 fps processing
- <100ms latency
- Smooth UI

## Test Case
```python
def test_performance():
    fps = measure_processing_speed()
    assert fps >= 10
    assert latency < 100  # ms
```""",
        "labels": ["P3-low", "performance", "enhancement"],
        "priority": 3
    },
    {
        "title": "[P3] Add error recovery and logging",
        "body": """## Description
Robust error handling.

## Tasks
- [ ] Add try-catch blocks
- [ ] Implement retries
- [ ] Create error logs
- [ ] Add monitoring

## Acceptance Criteria
- No crashes
- Auto-recovers
- Clear logs

## Test Case
```python
def test_error_recovery():
    trigger_error()
    assert system_still_running() == True
    assert error_logged() == True
```""",
        "labels": ["P3-low", "reliability", "enhancement"],
        "priority": 3
    },
    {
        "title": "[P3] Implement data backup system",
        "body": """## Description
Backup training data and models.

## Tasks
- [ ] Auto backup schedule
- [ ] Version control
- [ ] Cloud storage option
- [ ] Restore function

## Acceptance Criteria
- Daily backups
- Easy restore
- No data loss

## Test Case
```python
def test_backup():
    backup_id = create_backup()
    restore_backup(backup_id)
    assert data_intact() == True
```""",
        "labels": ["P3-low", "reliability", "feature"],
        "priority": 3
    },

    # ==========================================
    # PHASE 9: TESTING & VALIDATION
    # ==========================================
    {
        "title": "[P2] Create comprehensive test suite",
        "body": """## Description
Full test coverage for all features.

## Tasks
- [ ] Unit tests for each module
- [ ] Integration tests
- [ ] End-to-end tests
- [ ] Performance tests

## Acceptance Criteria
- >80% code coverage
- All tests pass
- CI/CD ready

## Test Case
```python
def test_coverage():
    coverage = run_all_tests()
    assert coverage['percentage'] > 80
    assert coverage['failed'] == 0
```""",
        "labels": ["P2-medium", "testing", "quality"],
        "priority": 2
    },
    {
        "title": "[P2] Add match validation against official scores",
        "body": """## Description
Validate system against official match scores.

## Tasks
- [ ] Collect official scores
- [ ] Process same videos
- [ ] Compare results
- [ ] Calculate accuracy

## Acceptance Criteria
- >90% match with official
- Identifies discrepancies
- Generates report

## Test Case
```python
def test_validation():
    accuracy = validate_against_official(match_videos)
    assert accuracy > 0.90
```""",
        "labels": ["P2-medium", "testing", "validation"],
        "priority": 2
    },

    # ==========================================
    # PHASE 10: DOCUMENTATION
    # ==========================================
    {
        "title": "[P3] Create user documentation",
        "body": """## Description
Complete user guide.

## Tasks
- [ ] Installation guide
- [ ] User manual
- [ ] Video tutorials
- [ ] FAQ section

## Acceptance Criteria
- Clear instructions
- Complete coverage
- Easy to follow

## Test Case
```python
def test_docs():
    docs = load_documentation()
    assert docs['complete'] == True
    assert docs['has_examples'] == True
```""",
        "labels": ["P3-low", "documentation", "quality"],
        "priority": 3
    },
    {
        "title": "[P3] Create API documentation",
        "body": """## Description
Document all APIs.

## Tasks
- [ ] Document endpoints
- [ ] Add examples
- [ ] Create OpenAPI spec
- [ ] Generate client SDKs

## Acceptance Criteria
- All endpoints documented
- Examples work
- OpenAPI valid

## Test Case
```python
def test_api_docs():
    spec = load_openapi_spec()
    assert spec['valid'] == True
    assert len(spec['endpoints']) > 0
```""",
        "labels": ["P3-low", "documentation", "quality"],
        "priority": 3
    }
]

def create_complete_issues():
    """Create complete GitHub issues"""
    
    # Sort by priority
    ALL_ISSUES.sort(key=lambda x: x['priority'])
    
    # Create files
    with open('github_issues_complete.json', 'w') as f:
        json.dump(ALL_ISSUES, f, indent=2)
    
    # Create markdown
    create_complete_markdown()
    
    print(f"✅ Created {len(ALL_ISSUES)} complete issues")
    
    # Statistics
    by_priority = {}
    for issue in ALL_ISSUES:
        p = issue['priority']
        if p not in by_priority:
            by_priority[p] = []
        by_priority[p].append(issue)
    
    print("\n📊 Issue Statistics:")
    for p in sorted(by_priority.keys()):
        priority_name = ["P0-Critical", "P1-High", "P2-Medium", "P3-Low"][p]
        print(f"  {priority_name}: {len(by_priority[p])} issues")
    
    print(f"\n📦 Total Issues: {len(ALL_ISSUES)}")
    print("\n✅ Files created:")
    print("  - github_issues_complete.json")
    print("  - COMPLETE_GITHUB_ISSUES.md")

def create_complete_markdown():
    """Create complete markdown file"""
    
    md = """# COMPLETE GitHub Issues - BJJ AI Scorekeeping System

## 📋 Total Issues: 37

This is the COMPLETE list of everything needed to make this a real, working application.

## Priority Levels
- **P0 (Critical)**: System is broken without these (4 issues)
- **P1 (High)**: Core functionality for MVP (10 issues)
- **P2 (Medium)**: Important for production (13 issues)
- **P3 (Low)**: Enhancements and optimizations (10 issues)

---

## PHASE 0: CRITICAL FIXES (Must do TODAY)
"""
    
    # Group by priority
    by_priority = {}
    for issue in ALL_ISSUES:
        p = issue['priority']
        if p not in by_priority:
            by_priority[p] = []
        by_priority[p].append(issue)
    
    # P0 Issues
    md += "\n### 🔴 P0 - System Broken (Do These First!)\n\n"
    for i, issue in enumerate(by_priority.get(0, []), 1):
        md += f"{i}. [ ] **{issue['title']}**\n"
        labels = ", ".join([f"`{l}`" for l in issue['labels']])
        md += f"   - Labels: {labels}\n"
        md += f"   - Status: ⏳ Not Started\n\n"
    
    # P1 Issues
    md += "\n## PHASE 1: CORE FUNCTIONALITY\n\n"
    md += "### 🟠 P1 - MVP Features\n\n"
    for i, issue in enumerate(by_priority.get(1, []), 1):
        md += f"{i}. [ ] **{issue['title']}**\n"
        labels = ", ".join([f"`{l}`" for l in issue['labels']])
        md += f"   - Labels: {labels}\n\n"
    
    # P2 Issues
    md += "\n## PHASE 2: PRODUCTION FEATURES\n\n"
    md += "### 🟡 P2 - Important Features\n\n"
    for i, issue in enumerate(by_priority.get(2, []), 1):
        md += f"{i}. [ ] **{issue['title']}**\n"
        labels = ", ".join([f"`{l}`" for l in issue['labels']])
        md += f"   - Labels: {labels}\n\n"
    
    # P3 Issues
    md += "\n## PHASE 3: ENHANCEMENTS\n\n"
    md += "### 🟢 P3 - Nice to Have\n\n"
    for i, issue in enumerate(by_priority.get(3, []), 1):
        md += f"{i}. [ ] **{issue['title']}**\n"
        labels = ", ".join([f"`{l}`" for l in issue['labels']])
        md += f"   - Labels: {labels}\n\n"
    
    # Implementation plan
    md += """
---

## 📅 Implementation Timeline

### Week 1: Fix What's Broken (P0 + Critical P1)
- [ ] Connect real model to Detection Test
- [ ] Fix Video Simulation
- [ ] Show saved clips
- [ ] Fix arm/bracelet detection
- [ ] Basic scoring working

### Week 2: Core Features (P1)
- [ ] YouTube processing
- [ ] IBJJF rules
- [ ] Fighter identification
- [ ] Match state tracking

### Week 3: Automation (P2)
- [ ] Auto-labeling
- [ ] Nightly training
- [ ] Progress tracking
- [ ] Model metrics

### Week 4: Polish (P3)
- [ ] All 18 gestures
- [ ] Performance optimization
- [ ] Documentation
- [ ] Testing

---

## 🚀 How to Start

1. **Create GitHub Repository**
```bash
# Create repo (you need to be logged in)
gh repo create bjj-ai-scorekeeping --public --clone

# Or manually on GitHub.com
```

2. **Import All Issues**
```bash
# Using GitHub CLI
cat github_issues_complete.json | jq -c '.[]' | while read issue; do
  title=$(echo $issue | jq -r '.title')
  body=$(echo $issue | jq -r '.body')
  labels=$(echo $issue | jq -r '.labels | join(",")')
  gh issue create --title "$title" --body "$body" --label "$labels"
done
```

3. **Start with P0 Issues**
- These are critical fixes
- System doesn't work without them
- Should take 2-3 hours total

---

## 📈 Progress Tracking

### Current Status
- ✅ Model trained (9 gestures)
- ✅ 43 labels collected
- ❌ Nothing uses the model
- ❌ UI shows fake data
- ❌ No automation

### Target Status (4 weeks)
- ✅ All 18 gestures working
- ✅ Real-time video scoring
- ✅ Automated training
- ✅ Production ready
- ✅ >90% accuracy

---

## 💡 Remember

**Every issue must include:**
1. Clear description
2. Acceptance criteria
3. Test case
4. Proof of completion

**Work on issues in order:**
P0 → P1 → P2 → P3

**Update status as you go:**
Not Started → In Progress → Testing → Complete
"""
    
    with open('COMPLETE_GITHUB_ISSUES.md', 'w') as f:
        f.write(md)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("CREATING COMPLETE GITHUB ISSUES")
    print("="*60)
    create_complete_issues()