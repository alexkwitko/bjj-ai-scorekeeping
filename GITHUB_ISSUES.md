# BJJ AI Scorekeeping - GitHub Issues

## Issue Priority Levels
- **P0 (Critical)**: Must fix immediately - System doesn't work without these
- **P1 (High)**: Core functionality - Needed for MVP
- **P2 (Medium)**: Important features - Needed for production
- **P3 (Low)**: Nice to have - Improvements and optimizations

## All Issues by Priority

### P0-Critical Priority

- [ ] **#1** [P0] Fix Detection Test - Connect to REAL trained model (`P0-critical`, `quick-win`, `detection`)
- [ ] **#2** [P0] Fix Video Simulation - Connect to real_video_scorer.py (`P0-critical`, `quick-win`, `scoring`)
- [ ] **#3** [P0] Fix Saved Clips Viewer - Show actual videos (`P0-critical`, `quick-win`, `ui`)
- [ ] **#4** [BUG] Manual labeling work appears lost (`bug`, `ui`, `P0-critical`)

### P1-High Priority

- [ ] **#5** [P1] Fix arm side detection (left/right) (`P1-high`, `detection`, `bug`)
- [ ] **#6** [P1] Implement bracelet/watch color detection (`P1-high`, `detection`, `feature`)
- [ ] **#7** [P1] Add fighter identification (gi colors) (`P1-high`, `detection`, `feature`)
- [ ] **#8** [P1] Process YouTube URLs in real-time (`P1-high`, `video`, `feature`)
- [ ] **#9** [P1] Implement IBJJF scoring rules (`P1-high`, `scoring`, `feature`)
- [ ] **#10** [BUG] MoviePy import error in auto-labeler (`bug`, `video`, `P1-high`)

### P2-Medium Priority

- [ ] **#11** [P2] Fix YouTube auto-labeling (`P2-medium`, `labeling`, `feature`)
- [ ] **#12** [P2] Create nightly training script (`P2-medium`, `automation`, `feature`)
- [ ] **#13** [P2] Setup scheduler (cron/Task Scheduler) (`P2-medium`, `automation`, `feature`)

### P3-Low Priority

- [ ] **#14** [P3] Add all 18 IBJJF gestures (`P3-low`, `model`, `enhancement`)
- [ ] **#15** [P3] Fix Model Quality page with real metrics (`P3-low`, `monitoring`, `bug`)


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
