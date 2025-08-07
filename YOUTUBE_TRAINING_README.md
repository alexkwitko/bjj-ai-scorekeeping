# 📹 YouTube Training System for BJJ AI Scorekeeping

## Overview

The YouTube Training System automatically downloads BJJ competition videos from YouTube, extracts clips, and provides a web interface for labeling referee control gestures. This creates training data to improve the AI's gesture recognition accuracy.

## 🎯 Features

- ✅ **Video Registry**: Tracks processed videos and prevents duplicates
- ✅ **Automatic Downloading**: Uses yt-dlp to download YouTube videos
- ✅ **Clip Extraction**: Splits videos into 10-second clips with thumbnails
- ✅ **Web Labeling Interface**: Easy-to-use interface for gesture labeling
- ✅ **Blacklist System**: Prevents processing unwanted videos
- ✅ **Training Statistics**: Comprehensive tracking of labeling progress
- ✅ **ML Integration**: Direct integration with control gesture training

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Process Your First Video

```bash
# Process the BJJ video you specified
python process_youtube_video.py
```

This will:
- Download: `https://www.youtube.com/watch?v=xZBMwn1OlLw`
- Extract clips every 10 seconds
- Create thumbnails for easy identification
- Store everything in `youtube_training_data/`

### 3. Start Labeling

```bash
# Start the Flask app
python app.py
```

Then go to: **http://127.0.0.1:5001/youtube_training**

## 🏷️ Labeling Interface

### Gesture Types Available:

1. **Advantage** - Arm extended to side, palm down
2. **Stop/Pause** - Both arms up, palms down ("Parou")  
3. **Start/Resume** - Verbal + gesture ("Combate")
4. **Winner Declaration** - Raising winner's arm
5. **Disqualification** - Arms crossed in X shape
6. **Gi Adjustment** - Arms crossed downward at waist
7. **Belt Adjustment** - Hands at waist, fists clenched
8. **Boundary Warning** - Open palm, circular motion
9. **Stalling Warning** - Pointing at athlete
10. **No Gesture** - No significant gesture visible

### Keyboard Shortcuts:

- **Space**: Play/Pause video
- **Arrow Keys**: Seek video (±5s)
- **Numbers 1-10**: Select gesture type
- **Enter**: Submit label
- **Escape**: Skip clip

### Labeling Tips:

- 🎯 **Watch the full clip** - Some gestures happen at the end
- 🔍 **Look for referee arms** - Focus on referee movements, not fighters
- ⚡ **Use keyboard shortcuts** - Much faster than mouse clicks
- 📝 **Add notes** - For unclear or complex situations
- 🎚️ **Adjust confidence** - Lower for unclear gestures

## 🔧 API Usage

### Add Video URL
```bash
curl -X POST http://127.0.0.1:5001/youtube_training/add_video \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID"}'
```

### Process Video Pipeline
```bash
curl -X POST http://127.0.0.1:5001/youtube_training/process_video \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID", "clip_duration": 10}'
```

### Get Statistics
```bash
curl http://127.0.0.1:5001/youtube_training/statistics
```

### Blacklist URL
```bash
curl -X POST http://127.0.0.1:5001/youtube_training/blacklist \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=BAD_VIDEO", "reason": "No referee visible"}'
```

## 📁 File Structure

```
youtube_training_data/
├── videos/                 # Downloaded YouTube videos
│   ├── xZBMwn1OlLw.mp4    # Video files
│   └── xZBMwn1OlLw.info.json
├── clips/                  # Extracted 10s clips  
│   ├── xZBMwn1OlLw_0000_0010.mp4
│   ├── xZBMwn1OlLw_0010_0020.mp4
│   └── ...
├── thumbnails/            # Clip thumbnails
│   ├── xZBMwn1OlLw_0000_0010.jpg
│   └── ...
├── training_data/         # ML training data
└── training_registry.db   # SQLite database
```

## 📊 Database Schema

### Videos Table
- `video_id` - YouTube video ID
- `url` - Original YouTube URL  
- `title` - Video title
- `duration_seconds` - Video length
- `status` - Processing status
- `clips_count` - Number of clips extracted
- `labeled_clips` - Number of clips labeled

### Clips Table  
- `clip_id` - Unique clip identifier
- `video_id` - Parent video ID
- `start_time` / `end_time` - Clip timing
- `status` - Labeling status
- `gesture_label` - Assigned gesture
- `confidence` - Label confidence
- `labeled_by` - Who labeled it

### URL Blacklist
- `url` - Blacklisted URL
- `reason` - Why it was blacklisted
- `added_date` - When blacklisted

## 🎯 Training Integration

After labeling clips, train the ML model:

```bash
# Train with real labeled data
python train_control_gestures.py --retrain

# Validate model performance
python train_control_gestures.py --validate
```

The system will:
1. Convert labeled clips to training features
2. Train the control gesture classifier
3. Update the hybrid gesture system
4. Improve real-time gesture recognition

## 🚫 Video Selection Guidelines

### ✅ Good Training Videos:
- **Clear referee visibility** - Referee clearly visible
- **High quality** - 720p+ resolution preferred  
- **Good lighting** - Well-lit competition area
- **Full matches** - Complete BJJ competition footage
- **Official competitions** - IBJJF, ADCC, major tournaments
- **Multiple gesture types** - Videos with various referee signals

### ❌ Avoid These Videos:
- **Poor quality** - Low resolution or pixelated
- **Referee not visible** - Camera focused only on fighters
- **Training footage** - Non-competition rolling
- **Highlight reels** - Edited montages
- **Non-BJJ content** - Other martial arts
- **Commentary only** - Audio-only analysis videos

## 📈 Progress Tracking

Monitor your labeling progress:

```python
from youtube_training_manager import get_youtube_training_manager

manager = get_youtube_training_manager()
stats = manager.get_training_statistics()

print(f"Total clips: {stats['total_clips']}")
print(f"Labeled clips: {stats['labeled_clips']}")
print(f"Progress: {stats['labeled_clips']/stats['total_clips']*100:.1f}%")
```

## 🔄 Continuous Learning

The system supports continuous improvement:

1. **Label new clips** - Keep adding training data
2. **Retrain regularly** - Monthly retraining recommended  
3. **Monitor accuracy** - Track model performance
4. **Add difficult cases** - Focus on edge cases and errors

## 🛠️ Troubleshooting

### Video Download Fails
- Check internet connection
- Verify YouTube URL is accessible
- Some videos may be geo-blocked or private

### Clips Not Loading
- Check `youtube_training_data/clips/` directory exists
- Verify video files were created successfully
- Check Flask app is serving static files correctly

### Labeling Interface Issues  
- Ensure JavaScript is enabled
- Check browser console for errors
- Try refreshing the page

### Database Errors
- Check SQLite database permissions
- Verify `youtube_training_data/` directory is writable
- Restart the application if needed

## 🎯 Next Steps

1. **Process more videos** - Build a larger training dataset
2. **Invite labelers** - Get help from BJJ referees and experts  
3. **Quality control** - Review and verify labels
4. **Train models** - Regular retraining with new data
5. **Test accuracy** - Validate on real competition footage

## 📞 Support

For issues or questions:
1. Check this README first
2. Look at application logs
3. Review the database for data integrity
4. Test with a simple video first

Happy training! 🥋