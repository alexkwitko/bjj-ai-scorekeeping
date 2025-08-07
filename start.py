#!/usr/bin/env python3
"""
Startup script for BJJ Gesture AI System
Checks dependencies and launches the application
"""

import os
import sys
import subprocess
import importlib.util

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✓ Python version: {sys.version.split()[0]}")
    return True

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'flask',
        'tensorflow',
        'mediapipe',
        'opencv-python',
        'numpy',
        'pillow',
        'scikit-learn',
        'matplotlib',
        'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
            elif package == 'pillow':
                import PIL
            elif package == 'scikit-learn':
                import sklearn
            else:
                importlib.import_module(package)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install missing packages with:")
        print("pip install -r requirements.txt")
        return False
    
    return True

def check_yt_dlp():
    """Check if yt-dlp is available"""
    try:
        result = subprocess.run(['yt-dlp', '--version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ yt-dlp is available (version: {result.stdout.strip()})")
            return True
        else:
            print("✗ yt-dlp is not working properly")
            return False
    except FileNotFoundError:
        print("✗ yt-dlp is not installed")
        print("Install with: pip install yt-dlp")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        'gesture_data',
        'gesture_data/videos',
        'gesture_data/frames',
        'gesture_data/model',
        'scoring',
        'templates',
        'static/css'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✓ All directories created/verified")

def check_files():
    """Check if all required files exist"""
    required_files = [
        'app.py',
        'utils.py',
        'scoring.py',
        'gesture_model.py',
        'winner_detection.py',
        'requirements.txt',
        'templates/index.html',
        'templates/admin.html',
        'templates/test.html',
        'static/css/style.css'
    ]
    
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file} exists")
        else:
            print(f"✗ {file} is missing")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        return False
    
    return True

def main():
    """Main startup function"""
    print("BJJ Gesture AI System - Startup Check")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    print()
    
    # Check dependencies
    if not check_dependencies():
        return False
    
    print()
    
    # Check yt-dlp
    if not check_yt_dlp():
        print("Note: YouTube download functionality will not work")
    
    print()
    
    # Create directories
    create_directories()
    
    print()
    
    # Check files
    if not check_files():
        return False
    
    print("\n" + "=" * 50)
    print("🎉 All checks passed! Starting application...")
    print("=" * 50)
    
    # Import and run the app
    try:
        from app import app
        print("✓ Application imported successfully")
        print("\nStarting Flask development server...")
        print("Open your browser and go to: http://localhost:5000")
        print("Press Ctrl+C to stop the server")
        print()
        
        app.run(debug=True, host='0.0.0.0', port=5000)
        
    except Exception as e:
        print(f"❌ Failed to start application: {e}")
        return False

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1) 