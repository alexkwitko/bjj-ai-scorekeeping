#!/usr/bin/env python3
"""
Create GitHub Issues for BJJ AI Scorekeeping System
This script creates all the issues from our master todo list
"""

import json
from datetime import datetime

# All issues organized by priority and phase
ISSUES = [
    # CRITICAL - QUICK WINS (Do First)
    {
        "title": "[P0] Fix Detection Test - Connect to REAL trained model",
        "body": """## Description
The Detection Test page currently uses fake/mock detection. We need to connect it to our real trained model (301KB .pkl file).

## Current State
- ❌ Uses fake detection returning hardcoded values
- ❌ Doesn't use the trained model at all

## Expected Result
- ✅ Uses real_training_pipeline.py model
- ✅ Shows actual gesture predictions with confidence
- ✅ Real-time detection from webcam

## Implementation
1. Load models/bjj_gesture_model_latest.pkl
2. Use real_training_pipeline.predict_gesture()
3. Display results in UI

## Test Case
```python
def test_detection_uses_real_model():
    # Load Detection Test page
    # Verify model is loaded
    # Show hand gesture
    # Verify real prediction (not mock)
    assert detected_gesture in trained_gestures
    assert confidence > 0 and confidence < 1
```

## Time Estimate: 30 minutes""",
        "labels": ["P0-critical", "quick-win", "detection"],
        "milestone": "MVP",
        "priority": 0
    },
    {
        "title": "[P0] Fix Video Simulation - Connect to real_video_scorer.py",
        "body": """## Description
Video Simulation page exists but doesn't actually score videos. Connect it to our real scorer.

## Current State
- ❌ Page exists but doesn't process videos
- ❌ No scoring happens
- ❌ Returns fake results

## Expected Result
- ✅ Processes YouTube videos
- ✅ Shows real-time scoring
- ✅ Uses trained model for detection

## Implementation
1. Connect to real_video_scorer.py
2. Process video frames
3. Display scores in real-time
4. Show gesture timeline

## Test Case
```python
def test_video_simulation_scoring():
    # Load test video
    # Run scoring
    # Verify gestures detected
    # Verify scores calculated
    assert final_score['fighter_left']['score'] >= 0
    assert len(timeline) > 0
```

## Time Estimate: 1 hour""",
        "labels": ["P0-critical", "quick-win", "scoring"],
        "milestone": "MVP",
        "priority": 0
    },
    {
        "title": "[P0] Fix Saved Clips Viewer - Show actual videos",
        "body": """## Description
Saved Clips Viewer shows empty player. Need to list actual videos and make them playable.

## Current State
- ❌ No videos listed
- ❌ Can't click to play
- ❌ Timeline doesn't work

## Expected Result
- ✅ Lists all videos in static/downloads/
- ✅ Click video to play
- ✅ Shows labels on timeline

## Test Case
```python
def test_saved_clips_viewer():
    # Load saved clips page
    # Verify videos listed
    # Click video
    # Verify it plays
    assert len(video_list) > 0
    assert video_player.src != ""
```

## Time Estimate: 30 minutes""",
        "labels": ["P0-critical", "quick-win", "ui"],
        "milestone": "MVP",
        "priority": 0
    },
    
    # PHASE 1: CORE DETECTION
    {
        "title": "[P1] Fix arm side detection (left/right)",
        "body": """## Description
Arm detection is flipped and unreliable. Need proper left/right detection.

## Current State
- ❌ Left/right detection is flipped
- ❌ Low confidence
- ❌ Inconsistent results

## Expected Result
- ✅ Correctly identifies left vs right arm
- ✅ Handles camera flip
- ✅ >90% accuracy

## Test Case
```python
def test_arm_side_detection():
    # Show left hand
    assert detect_arm_side(left_hand_frame) == "left"
    # Show right hand  
    assert detect_arm_side(right_hand_frame) == "right"
```""",
        "labels": ["P1-high", "detection", "bug"],
        "milestone": "Core Detection",
        "priority": 1
    },
    {
        "title": "[P1] Implement bracelet/watch color detection",
        "body": """## Description
Need to detect referee bracelet colors for fighter identification.

## Current State
- ❌ Returns random/fake results
- ❌ No actual color detection

## Expected Result
- ✅ Detects bracelet presence
- ✅ Identifies color (yellow/green)
- ✅ Detects watch

## Test Case
```python
def test_bracelet_detection():
    # Frame with yellow bracelet
    result = detect_bracelet(frame)
    assert result['bracelet_detected'] == True
    assert result['bracelet_color'] == 'yellow'
```""",
        "labels": ["P1-high", "detection", "feature"],
        "milestone": "Core Detection",
        "priority": 1
    },
    {
        "title": "[P1] Add fighter identification (gi colors)",
        "body": """## Description
Identify fighters by gi color and position.

## Current State
- ❌ No fighter identification
- ❌ Can't map gestures to fighters

## Expected Result
- ✅ Detect white vs blue gi
- ✅ Track fighter positions
- ✅ Map referee arm to fighter

## Test Case
```python
def test_fighter_identification():
    fighters = identify_fighters(frame)
    assert fighters['left']['gi_color'] in ['white', 'blue']
    assert fighters['right']['gi_color'] in ['white', 'blue']
```""",
        "labels": ["P1-high", "detection", "feature"],
        "milestone": "Core Detection",
        "priority": 1
    },
    
    # PHASE 2: VIDEO SCORING
    {
        "title": "[P1] Process YouTube URLs in real-time",
        "body": """## Description
Download and process YouTube videos for scoring.

## Current State
- ❌ Download works but processing doesn't
- ❌ No real-time updates

## Expected Result
- ✅ Download YouTube video
- ✅ Process frames in real-time
- ✅ Show progress

## Test Case
```python
def test_youtube_processing():
    url = "https://youtube.com/watch?v=xxx"
    result = process_youtube(url)
    assert result['success'] == True
    assert len(result['timeline']) > 0
```""",
        "labels": ["P1-high", "video", "feature"],
        "milestone": "Video Scoring",
        "priority": 1
    },
    {
        "title": "[P1] Implement IBJJF scoring rules",
        "body": """## Description
Add proper IBJJF point system.

## Current State
- ❌ Basic scoring only
- ❌ No rule validation

## Expected Result
- ✅ 2, 3, 4 points
- ✅ Advantages
- ✅ Penalties
- ✅ Disqualification

## Test Case
```python
def test_ibjjf_scoring():
    # Test 2 points
    apply_gesture("2_points", "fighter_left")
    assert score['fighter_left'] == 2
    # Test penalty escalation
    apply_gesture("1st_penalty", "fighter_left")
    apply_gesture("2nd_penalty", "fighter_left")
    assert score['fighter_right'] == 1  # Advantage
```""",
        "labels": ["P1-high", "scoring", "feature"],
        "milestone": "Video Scoring",
        "priority": 1
    },
    
    # PHASE 3: DATA PIPELINE
    {
        "title": "[P2] Fix YouTube auto-labeling",
        "body": """## Description
Auto-labeling doesn't work. Need to use trained model.

## Current State
- ❌ MoviePy errors
- ❌ Doesn't use model

## Expected Result
- ✅ Process video
- ✅ Auto-detect gestures
- ✅ Save labels

## Test Case
```python
def test_auto_labeling():
    labels = auto_label_video("video.mp4")
    assert len(labels) > 0
    assert labels[0]['confidence'] > 0.7
```""",
        "labels": ["P2-medium", "labeling", "feature"],
        "milestone": "Data Pipeline",
        "priority": 2
    },
    
    # PHASE 4: AUTOMATED TRAINING
    {
        "title": "[P2] Create nightly training script",
        "body": """## Description
Automated training that runs on schedule.

## Current State
- ❌ No automation
- ❌ Manual only

## Expected Result
- ✅ Downloads videos
- ✅ Labels data
- ✅ Retrains model
- ✅ Sends report

## Test Case
```python
def test_nightly_training():
    result = run_nightly_training()
    assert result['videos_processed'] > 0
    assert result['model_updated'] == True
```""",
        "labels": ["P2-medium", "automation", "feature"],
        "milestone": "Automation",
        "priority": 2
    },
    {
        "title": "[P2] Setup scheduler (cron/Task Scheduler)",
        "body": """## Description
Schedule nightly training to run automatically.

## Current State
- ❌ No scheduling
- ❌ Manual trigger only

## Expected Result
- ✅ Runs at scheduled time
- ✅ Configurable schedule
- ✅ Error recovery

## Test Case
```python
def test_scheduler():
    schedule = get_schedule()
    assert schedule['enabled'] == True
    assert schedule['next_run'] != None
```""",
        "labels": ["P2-medium", "automation", "feature"],
        "milestone": "Automation",
        "priority": 2
    },
    
    # PHASE 5: MODEL IMPROVEMENT
    {
        "title": "[P3] Add all 18 IBJJF gestures",
        "body": """## Description
Expand from 9 to all 18 official gestures.

## Current State
- ❌ Only 9 gestures
- ❌ Missing key gestures

## Expected Result
- ✅ All 18 IBJJF gestures
- ✅ Balanced dataset
- ✅ >80% accuracy

## Gestures to Add:
- fix_gi
- medical_timeout
- reset_position
- illegal_grip
- stalling
- out_of_bounds
- submission
- verbal_warning
- match_end

## Test Case
```python
def test_all_gestures():
    model = load_model()
    assert len(model.classes) == 18
    for gesture in IBJJF_GESTURES:
        assert gesture in model.classes
```""",
        "labels": ["P3-low", "model", "enhancement"],
        "milestone": "Model Improvement",
        "priority": 3
    },
    
    # PHASE 6: MONITORING
    {
        "title": "[P3] Fix Model Quality page with real metrics",
        "body": """## Description
Model Quality page shows fake data. Need real metrics.

## Current State
- ❌ Hardcoded percentages
- ❌ Fake confusion matrix

## Expected Result
- ✅ Real accuracy metrics
- ✅ Per-gesture performance
- ✅ Training history
- ✅ Confusion matrix

## Test Case
```python
def test_model_quality_page():
    metrics = get_model_metrics()
    assert metrics['accuracy'] > 0
    assert metrics['accuracy'] < 1
    assert len(metrics['per_class']) == 9
```""",
        "labels": ["P3-low", "monitoring", "bug"],
        "milestone": "Monitoring",
        "priority": 3
    },
    
    # BUGS TO FIX
    {
        "title": "[BUG] MoviePy import error in auto-labeler",
        "body": """## Description
Auto-labeler fails with MoviePy import error.

## Error
```
Error: No module named 'moviepy.editor'
```

## Solution
Already implemented fallback to OpenCV, just need to use it.

## Test Case
```python
def test_video_processing_fallback():
    # Should work even without MoviePy
    result = process_video_with_fallback("video.mp4")
    assert result['success'] == True
```""",
        "labels": ["bug", "video", "P1-high"],
        "milestone": "MVP",
        "priority": 1
    },
    {
        "title": "[BUG] Manual labeling work appears lost",
        "body": """## Description
User thinks manual labeling work is lost.

## Reality
Work is saved in static/labels/*.json, just not visible in UI.

## Solution
Show saved labels in UI.

## Test Case
```python
def test_saved_labels_visible():
    labels = load_saved_labels()
    assert len(labels) > 0
    # Should show in UI
    assert ui_shows_labels() == True
```""",
        "labels": ["bug", "ui", "P0-critical"],
        "milestone": "MVP",
        "priority": 0
    }
]

def create_issues_json():
    """Create JSON file with all issues for GitHub import"""
    
    # Sort by priority
    ISSUES.sort(key=lambda x: x['priority'])
    
    # Create GitHub-compatible format
    github_issues = []
    for i, issue in enumerate(ISSUES, 1):
        github_issue = {
            "number": i,
            "title": issue["title"],
            "body": issue["body"],
            "labels": issue["labels"],
            "milestone": issue.get("milestone", ""),
            "state": "open",
            "created_at": datetime.now().isoformat(),
            "priority": issue["priority"]
        }
        github_issues.append(github_issue)
    
    # Save to file
    with open('github_issues.json', 'w') as f:
        json.dump(github_issues, f, indent=2)
    
    print(f"✅ Created {len(github_issues)} issues in github_issues.json")
    
    # Also create markdown summary
    create_issues_markdown(github_issues)
    
    return github_issues

def create_issues_markdown(issues):
    """Create markdown file with all issues for easy viewing"""
    
    md_content = """# BJJ AI Scorekeeping - GitHub Issues

## Issue Priority Levels
- **P0 (Critical)**: Must fix immediately - System doesn't work without these
- **P1 (High)**: Core functionality - Needed for MVP
- **P2 (Medium)**: Important features - Needed for production
- **P3 (Low)**: Nice to have - Improvements and optimizations

## All Issues by Priority

"""
    
    # Group by priority
    by_priority = {}
    for issue in issues:
        p = issue['priority']
        if p not in by_priority:
            by_priority[p] = []
        by_priority[p].append(issue)
    
    # Write each priority group
    for priority in sorted(by_priority.keys()):
        priority_name = ["P0-Critical", "P1-High", "P2-Medium", "P3-Low"][priority]
        md_content += f"### {priority_name} Priority\n\n"
        
        for issue in by_priority[priority]:
            labels = ", ".join([f"`{l}`" for l in issue['labels']])
            md_content += f"- [ ] **#{issue['number']}** {issue['title']} ({labels})\n"
        
        md_content += "\n"
    
    # Add implementation plan
    md_content += """
## Implementation Plan

### Week 1: MVP (P0 Issues)
- Fix Detection Test with real model
- Fix Video Simulation 
- Fix Saved Clips Viewer
- Show saved labels

### Week 2: Core Features (P1 Issues)
- Fix arm/bracelet detection
- Implement IBJJF scoring
- Process YouTube videos
- Fighter identification

### Week 3: Automation (P2 Issues)
- Auto-labeling
- Nightly training
- Scheduler setup
- Progress tracking

### Week 4: Polish (P3 Issues)
- All 18 gestures
- Model quality metrics
- Performance optimization
- Documentation

## How to Use These Issues

1. **Create GitHub Repository**
```bash
git init
git add .
git commit -m "Initial commit with real training pipeline"
gh repo create bjj-ai-scorekeeping --public
git push -u origin main
```

2. **Import Issues to GitHub**
```bash
# Use GitHub CLI to create issues
gh issue create --title "Issue Title" --body "Issue Body" --label "label1,label2"

# Or use the GitHub web interface to bulk import
```

3. **Track Progress**
- Assign issues to milestones
- Update issue status as you work
- Add test results to issues
- Close when complete with test proof
"""
    
    with open('GITHUB_ISSUES.md', 'w') as f:
        f.write(md_content)
    
    print(f"✅ Created GITHUB_ISSUES.md with {len(issues)} issues")

def main():
    """Create all GitHub issues"""
    print("\n" + "="*60)
    print("CREATING GITHUB ISSUES FOR BJJ AI SCOREKEEPING")
    print("="*60)
    
    issues = create_issues_json()
    
    print(f"\nCreated {len(issues)} issues:")
    print(f"- P0 (Critical): {len([i for i in issues if i['priority'] == 0])} issues")
    print(f"- P1 (High): {len([i for i in issues if i['priority'] == 1])} issues")
    print(f"- P2 (Medium): {len([i for i in issues if i['priority'] == 2])} issues")
    print(f"- P3 (Low): {len([i for i in issues if i['priority'] == 3])} issues")
    
    print("\n📋 Files created:")
    print("- github_issues.json (for GitHub import)")
    print("- GITHUB_ISSUES.md (for easy viewing)")
    
    print("\n🚀 Next steps:")
    print("1. Create GitHub repo: gh repo create bjj-ai-scorekeeping --public")
    print("2. Push code: git push -u origin main")
    print("3. Import issues using GitHub web interface or CLI")
    print("4. Start with P0 issues first!")

if __name__ == "__main__":
    main()