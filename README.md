# BJJ Gesture AI System

An advanced AI-powered Brazilian Jiu-Jitsu scorekeeping system that uses computer vision to automatically detect referee gestures and award points in real-time.

## 🚀 Features

- **Real-time Gesture Detection**: Uses MediaPipe and TensorFlow to detect referee finger counts and arm movements
- **Automatic Scoring**: Automatically awards points based on detected gestures
- **Hybrid AI System**: Combines MediaPipe for scoring gestures and ML models for control gestures
- **YouTube Training**: Automatically downloads and processes YouTube videos for training data
- **Database Integration**: PostgreSQL database for match history and scoring logs
- **WebSocket Support**: Real-time updates via WebSocket connections
- **Authentication System**: Referee authentication with different permission levels
- **Backup System**: Automated backup and recovery system
- **GPU Optimization**: Optimized for Apple Silicon and other GPUs

## 📋 Requirements

- Python 3.8 or higher
- PostgreSQL database (optional, falls back to JSON files)
- Virtual environment (recommended)

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd AI_scorekeeping
   ```

2. **Create and activate virtual environment**:
   ```bash
   python3 -m venv bjj_gesture_env
   source bjj_gesture_env/bin/activate  # On macOS/Linux
   # or
   bjj_gesture_env\Scripts\activate  # On Windows
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up PostgreSQL (optional)**:
   - Install PostgreSQL
   - Create a database named `bjj_scorekeeping`
   - The app will automatically create tables on first run

## 🚀 Running the Application

### Method 1: Using the startup script (Recommended)
```bash
source bjj_gesture_env/bin/activate
python run_app.py
```

### Method 2: Using the original startup script
```bash
source bjj_gesture_env/bin/activate
python start.py
```

### Method 3: Direct Flask run
```bash
source bjj_gesture_env/bin/activate
python -c "from app import app; app.run(debug=True, host='0.0.0.0', port=5001)"
```

The application will be available at: **http://localhost:5001**

## 🎯 Usage

### Main Interfaces

1. **Home Page** (`/`): Upload videos and manage training data
2. **Admin Panel** (`/admin`): Manage videos, frames, and training data
3. **Test Interface** (`/test`): Real-time gesture detection testing
4. **Simple Test** (`/simple_test`): Basic finger counting test
5. **System Status** (`/system_status`): View system diagnostics

### Key Features

#### Real-time Gesture Detection
- Use the test interface to see real-time finger counting
- Camera-based gesture detection with confidence scores
- Automatic point awarding based on detected gestures

#### YouTube Training
- Upload YouTube URLs for automatic training data generation
- Automatic frame extraction and labeling
- Model training and validation

#### Match Management
- Start/pause/resume matches
- Automatic scoring based on referee gestures
- Match history and statistics

## 🔧 Configuration

### Database Configuration
The app automatically tries to connect to PostgreSQL. If unavailable, it falls back to JSON files.

### Camera Settings
- Default camera index: 0
- Can be configured in the camera test interface

### Model Settings
- Finger detection thresholds can be adjusted in the live debug interface
- Model confidence thresholds can be modified in the model quality interface

## 🐛 Troubleshooting

### Common Issues

1. **Port 5000 in use**: 
   - The app now runs on port 5001 by default
   - If you need to use port 5000, disable macOS AirPlay Receiver

2. **Camera not working**:
   - Check camera permissions
   - Try different camera indices in the camera test interface

3. **Database connection failed**:
   - The app will automatically fall back to JSON files
   - Check PostgreSQL installation and configuration

4. **MediaPipe initialization errors**:
   - These are usually warnings and the app will continue to work
   - Check internet connection for model downloads

### Debug Information

- Check the system status page for detailed diagnostics
- View logs in the console output
- Use the live debug interface to adjust detection parameters

## 📁 Project Structure

```
AI_scorekeeping/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── start.py              # Original startup script
├── run_app.py            # New startup script (port 5001)
├── templates/            # HTML templates
├── static/               # CSS, JS, and static files
├── gesture_data/         # Training data and models
├── scoring/              # Scoring system files
├── backups/              # Database backups
└── debug_frames/         # Debug frame images
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- MediaPipe for computer vision capabilities
- TensorFlow for machine learning framework
- Flask for web framework
- PostgreSQL for database support

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the system status page
3. Check the console logs for error messages
4. Create an issue in the repository

---

**Note**: This system is designed for BJJ competition scoring and should be used in conjunction with human referees for official matches. 