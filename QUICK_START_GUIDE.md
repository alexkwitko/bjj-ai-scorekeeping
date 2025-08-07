# 🚀 Quick Start Guide - BJJ AI Scorekeeping

## How to Use the App

### 1. **Start the App**
```bash
python run_app.py
```
Then open: **http://localhost:5001**

### 2. **Main Features**

#### 🎯 **Live Testing** (Test with your camera)
- **Live Match**: Full scoring system with camera
- **Simple Test**: Basic gesture detection
- **Finger Test**: Test finger counting
- **Camera Test**: Check if camera works

#### 🎓 **Training & AI** (Train the AI)
- **YouTube Training**: Add YouTube videos to train the AI
- **Admin Panel**: Manage training data
- **Model Quality**: Check AI performance

#### 📹 **Video Testing** (Test with videos)
- **Video Testing**: Upload videos to test
- **Video Simulation**: Test with YouTube URLs
- **YouTube Test**: Quick YouTube video testing

### 3. **How to Train the AI (YouTube Training)**

#### **Step 1: Add a YouTube Video**
1. Go to **http://localhost:5001/youtube_training**
2. Paste a YouTube URL (like: `https://www.youtube.com/watch?v=...`)
3. Click **"Process Video"**
4. Wait for the video to download and process

#### **Step 2: Label Clips (Optional)**
1. After processing, click **"Load Next Clip"**
2. Watch the video clip
3. Select the gesture type (2 fingers, 3 fingers, etc.)
4. Click **"Submit Label"**
5. Repeat for more clips

#### **Step 3: The AI Learns**
- The system automatically detects referee gestures
- You can optionally correct any mistakes
- The more videos you add, the better the AI gets!

### 4. **Example YouTube URLs to Try**
- IBJJF competition videos
- BJJ referee training videos
- Any video with clear referee hand signals

### 5. **Navigation**
- **Home** button: Go back to main menu
- **Dropdown menus**: Access all features
- **System Status**: Check if everything is working

### 6. **What the AI Detects**
- **2 Fingers**: Advantage
- **3 Fingers**: 3 points
- **4 Fingers**: 4 points
- **Stop/Pause**: Both arms up
- **Start/Resume**: "Combate" gesture
- **Winner**: Raising winner's arm

### 7. **Troubleshooting**
- **Camera not working**: Try "Camera Test" first
- **No clips loading**: Add a YouTube video first
- **App not starting**: Check if port 5001 is free

## 🎯 **Quick Start - 5 Minutes**

1. **Start app**: `python run_app.py`
2. **Open**: http://localhost:5001
3. **Click**: "YouTube Training"
4. **Paste**: A YouTube BJJ video URL
5. **Click**: "Process Video"
6. **Wait**: For processing to complete
7. **Click**: "Load Next Clip" to start labeling

That's it! The AI will automatically learn from the videos you add. 🚀
