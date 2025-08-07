# COMPLETE GitHub Issues - BJJ AI Scorekeeping System

## 📋 Total Issues: 37

This is the COMPLETE list of everything needed to make this a real, working application.

## Priority Levels
- **P0 (Critical)**: System is broken without these (4 issues)
- **P1 (High)**: Core functionality for MVP (10 issues)
- **P2 (Medium)**: Important for production (13 issues)
- **P3 (Low)**: Enhancements and optimizations (10 issues)

---

## PHASE 0: CRITICAL FIXES (Must do TODAY)

### 🔴 P0 - System Broken (Do These First!)

1. [ ] **[P0] Fix Detection Test - Connect to REAL trained model**
   - Labels: `P0-critical`, `detection`, `bug`
   - Status: ⏳ Not Started

2. [ ] **[P0] Fix Video Simulation - Connect to real scorer**
   - Labels: `P0-critical`, `scoring`, `bug`
   - Status: ⏳ Not Started

3. [ ] **[P0] Fix Saved Clips Viewer - List and play videos**
   - Labels: `P0-critical`, `ui`, `bug`
   - Status: ⏳ Not Started

4. [ ] **[P0] Show manual labeling work in UI**
   - Labels: `P0-critical`, `ui`, `bug`
   - Status: ⏳ Not Started


## PHASE 1: CORE FUNCTIONALITY

### 🟠 P1 - MVP Features

1. [ ] **[P1] Fix arm side detection - Currently flipped**
   - Labels: `P1-high`, `detection`, `bug`

2. [ ] **[P1] Implement real bracelet/watch detection**
   - Labels: `P1-high`, `detection`, `feature`

3. [ ] **[P1] Add fighter identification by gi color**
   - Labels: `P1-high`, `detection`, `feature`

4. [ ] **[P1] Fix referee identification**
   - Labels: `P1-high`, `detection`, `feature`

5. [ ] **[P1] Fix YouTube download reliability**
   - Labels: `P1-high`, `video`, `bug`

6. [ ] **[P1] Process YouTube videos in real-time**
   - Labels: `P1-high`, `video`, `feature`

7. [ ] **[P1] Add video timeline with gesture markers**
   - Labels: `P1-high`, `ui`, `feature`

8. [ ] **[P1] Implement IBJJF scoring rules**
   - Labels: `P1-high`, `scoring`, `feature`

9. [ ] **[P1] Map referee arm to correct fighter**
   - Labels: `P1-high`, `scoring`, `feature`

10. [ ] **[P1] Add match timer and state tracking**
   - Labels: `P1-high`, `scoring`, `feature`


## PHASE 2: PRODUCTION FEATURES

### 🟡 P2 - Important Features

1. [ ] **[P2] Fix YouTube auto-labeling with real model**
   - Labels: `P2-medium`, `training`, `feature`

2. [ ] **[P2] Create batch training data preparation**
   - Labels: `P2-medium`, `training`, `feature`

3. [ ] **[P2] Add model retraining pipeline**
   - Labels: `P2-medium`, `training`, `feature`

4. [ ] **[P2] Create nightly training script**
   - Labels: `P2-medium`, `automation`, `feature`

5. [ ] **[P2] Setup scheduler (cron/Task Scheduler)**
   - Labels: `P2-medium`, `automation`, `feature`

6. [ ] **[P2] Implement YouTube channel monitoring**
   - Labels: `P2-medium`, `automation`, `feature`

7. [ ] **[P2] Add training progress tracking**
   - Labels: `P2-medium`, `monitoring`, `feature`

8. [ ] **[P2] Fix Model Quality page - Show real metrics**
   - Labels: `P2-medium`, `ui`, `bug`

9. [ ] **[P2] Create match replay system**
   - Labels: `P2-medium`, `ui`, `feature`

10. [ ] **[P2] Add real-time confidence indicators**
   - Labels: `P2-medium`, `ui`, `feature`

11. [ ] **[P2] Create comprehensive test suite**
   - Labels: `P2-medium`, `testing`, `quality`

12. [ ] **[P2] Add match validation against official scores**
   - Labels: `P2-medium`, `testing`, `validation`


## PHASE 3: ENHANCEMENTS

### 🟢 P3 - Nice to Have

1. [ ] **[P3] Add all 18 IBJJF official gestures**
   - Labels: `P3-low`, `model`, `enhancement`

2. [ ] **[P3] Implement gesture sequences detection**
   - Labels: `P3-low`, `model`, `enhancement`

3. [ ] **[P3] Add multi-angle support**
   - Labels: `P3-low`, `model`, `enhancement`

4. [ ] **[P3] Create admin dashboard**
   - Labels: `P3-low`, `ui`, `feature`

5. [ ] **[P3] Optimize frame processing speed**
   - Labels: `P3-low`, `performance`, `enhancement`

6. [ ] **[P3] Add error recovery and logging**
   - Labels: `P3-low`, `reliability`, `enhancement`

7. [ ] **[P3] Implement data backup system**
   - Labels: `P3-low`, `reliability`, `feature`

8. [ ] **[P3] Create user documentation**
   - Labels: `P3-low`, `documentation`, `quality`

9. [ ] **[P3] Create API documentation**
   - Labels: `P3-low`, `documentation`, `quality`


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
