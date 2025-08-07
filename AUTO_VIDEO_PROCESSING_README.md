# 🤖 Automatic Video Processing for BJJ AI Scorekeeping

## Overview

This system automatically processes BJJ competition videos with **zero manual intervention**. It uses OCR timer detection to intelligently segment videos, and falls back to time-based cutting when needed. Perfect for building training datasets without requiring human supervision.

## ✨ Key Features

- 🤖 **Fully Automatic**: No manual intervention required
- ⏱️ **Smart Timer Detection**: Uses OCR to detect fight timers (5:00, 6:00, etc.)
- ✂️ **Intelligent Cutting**: Timer-based segmentation when possible, time-based fallback
- 📊 **Multiple Strategies**: Handles different video formats and timer styles
- 🎯 **Training Ready**: Outputs clips ready for gesture labeling
- 🔄 **Fallback Systems**: Always gets clips even when timer detection fails

## 🚀 Quick Start

### 1. Process Your First Video

```bash
# Process the default BJJ video (automatic)
python process_youtube_video_auto.py

# Or process any YouTube video
python process_youtube_video_auto.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### 2. What Happens Automatically

The system will:

1. **📥 Download** the YouTube video
2. **🔍 Analyze** for fight timers using OCR
3. **⏱️ Detect** timer-based fight segments (if possible)
4. **✂️ Cut** the video into 10-second training clips
5. **🖼️ Generate** thumbnails for each clip
6. **💾 Store** everything in the database

### 3. View Results

```bash
# Start the web interface
python app.py

# Go to the labeling interface
# http://127.0.0.1:5001/youtube_training
```

## 🧠 How It Works

### Timer Detection Strategy

The system looks for common BJJ timer formats:

- **5:00** - Adult matches
- **6:00** - Masters/Senior matches  
- **8:00** - Absolute/Open weight
- **10:00** - Special matches
- **4:00, 7:00** - Alternative formats

### Cutting Strategies

**Strategy 1: Timer-Based (Preferred)**
- OCR detects on-screen fight timer
- Segments video based on timer progression
- Focuses on actual fight footage
- Higher quality training data

**Strategy 2: Time-Based (Fallback)**
- Skips intro/outro (30s/15s)
- Cuts entire middle section into clips
- Overlapping 10-second segments
- Ensures we get clips even if timer fails

### Processing Pipeline

```
YouTube URL → Download → Timer Analysis → Smart Cutting → Database Storage
                                      ↓
                          Timer Found? ├─ YES → Timer-based segments
                                      └─ NO  → Time-based segments
```

## 📁 File Structure

```
auto_cut_data/                  # Automatic cutting output
├── clips/                      # 10-second training clips
│   ├── xZBMwn1OlLw_fight1_001_0030_0040.mp4
│   ├── xZBMwn1OlLw_fight1_002_0038_0048.mp4
│   └── ...
└── analysis/                   # Cutting analysis reports

youtube_training_data/          # YouTube processing
├── videos/                     # Downloaded videos
├── clips/                      # Clips (copied from auto_cut_data)
├── thumbnails/                 # Clip thumbnails
└── training_registry.db        # Processing database

fight_segmentation_data/        # Timer detection analysis
└── analysis/                   # Detailed timer analysis
```

## ⚙️ Configuration

Key parameters in `automatic_video_cutter.py`:

```python
clip_duration_seconds = 10      # Standard clip length
clip_overlap_seconds = 2        # Overlap between clips
skip_intro_seconds = 30         # Skip video intro
skip_outro_seconds = 15         # Skip video outro
```

Timer detection in `fight_timer_detector.py`:

```python
common_fight_durations = [300, 360, 480, 600]  # 5, 6, 8, 10 minutes
timer_regions = [
    (0.0, 0.0, 1.0, 0.2),    # Top of screen
    (0.0, 0.8, 1.0, 0.2),    # Bottom of screen
    (0.7, 0.0, 0.3, 0.3),    # Top right corner
]
```

## 📊 Processing Results

After processing, check results:

```python
from youtube_training_manager import get_youtube_training_manager

manager = get_youtube_training_manager()
stats = manager.get_training_statistics()

print(f"Videos processed: {stats['total_videos']}")
print(f"Clips created: {stats['total_clips']}")
print(f"Ready for labeling: {stats['unlabeled_clips']}")
```

## 🎯 Processing Different Video Types

### Single Match Videos (5-15 minutes)
- Timer detection usually works well
- Clean fight segmentation
- High-quality clips focused on actual fighting

### Tournament Footage (30+ minutes)
- Multiple fights detected
- Automatic separation into individual matches
- May fall back to time-based cutting for complex cases

### Training/Instructional Videos
- Time-based cutting used
- Extracts whatever content is available
- Good for diverse training data

## 🚫 Video Quality Guidelines

### ✅ Best Results:
- **Clear timers** visible on screen
- **High resolution** (720p+)  
- **Good lighting**
- **Official competition** footage
- **Referee clearly visible**

### ⚠️ May Work:
- **Lower resolution** but readable timers
- **Some camera movement**
- **Variable lighting**

### ❌ Poor Results:
- **No visible timer**
- **Very poor quality**
- **Heavily edited** footage
- **Non-competition** content

## 🔧 Troubleshooting

### Timer Detection Issues

```bash
# Check if OCR is working
python -c "import pytesseract; print(pytesseract.get_tesseract_version())"

# Test on a single frame
python -c "
from fight_timer_detector import get_fight_timer_detector
detector = get_fight_timer_detector()
# detector will log what it finds
"
```

### Low Clip Count

- Check video duration (very short videos = fewer clips)
- Verify video quality (poor quality = fallback to simple cutting)
- Look at processing logs for details

### No Clips Created

- Check internet connection for download
- Verify video URL is accessible
- Check disk space for video storage

## 📈 Performance Expectations

| Video Type | Processing Time | Expected Clips | Quality |
|------------|-----------------|----------------|---------|
| 5min Single Fight | 2-5 minutes | 20-40 clips | High |
| 15min Tournament | 5-10 minutes | 60-120 clips | High |
| 60min Multi-Fight | 15-30 minutes | 200-400 clips | Mixed |

## 🔄 Batch Processing

Process multiple videos:

```python
from youtube_training_manager import get_youtube_training_manager

urls = [
    "https://www.youtube.com/watch?v=VIDEO1",
    "https://www.youtube.com/watch?v=VIDEO2",
    "https://www.youtube.com/watch?v=VIDEO3"
]

manager = get_youtube_training_manager()

for url in urls:
    print(f"Processing {url}...")
    result = manager.process_video_pipeline(url)
    if result['success']:
        print(f"✅ Created {result['clips_created']} clips")
    else:
        print(f"❌ Failed: {result['error']}")
```

## 🎯 Next Steps

1. **Process videos**: Use the automatic system to build your dataset
2. **Label clips**: Use the web interface for gesture labeling
3. **Train models**: Run training with the labeled data
4. **Test accuracy**: Use the video testing system to validate

## 💡 Tips for Best Results

- **Start with official competition videos** (IBJJF, ADCC)
- **Use videos with clear camera angles** showing referee
- **Process multiple different tournaments** for variety
- **Check results periodically** and blacklist poor-quality videos
- **Label representative samples** from different tournaments

The system is designed to work automatically, but monitoring results helps optimize the training dataset quality.

Happy training! 🥋🤖