#!/usr/bin/env python3
"""
Simple startup script for BJJ Gesture AI System
Runs the application on port 5001 to avoid conflicts with macOS AirPlay
"""

import os
import sys

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    try:
        from app import app
        print("🎉 BJJ Gesture AI System starting...")
        print("📱 Open your browser and go to: http://localhost:5001")
        print("🛑 Press Ctrl+C to stop the server")
        print()
        
        app.run(debug=True, host='0.0.0.0', port=5001)
        
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting application: {e}")
        sys.exit(1) 