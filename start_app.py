#!/usr/bin/env python3
"""
Simple app starter script
"""

import os
import sys

# Ensure we're in the right directory
os.chdir('/Users/alexkwitko/Documents/Apps/AI_scorekeeping')

# Add current directory to Python path
sys.path.insert(0, os.getcwd())

try:
    print("🚀 Starting BJJ AI Scorekeeping System...")
    
    # Import Flask app
    from flask import Flask
    from app import app
    
    print("✅ App imported successfully")
    print("🌐 Starting server on http://127.0.0.1:5001")
    print("📝 Finger Testing: http://127.0.0.1:5001/finger_test")
    
    # Try different ports
    for port in [5001, 5000, 8080, 3000]:
        try:
            print(f"🔄 Trying port {port}...")
            app.run(
                host='127.0.0.1',
                port=port,
                debug=False,  # Disable debug to avoid issues
                threaded=True,
                use_reloader=False
            )
            break
        except Exception as e:
            print(f"❌ Port {port} failed: {e}")
            continue
    
except Exception as e:
    print(f"❌ Error starting app: {e}")
    import traceback
    traceback.print_exc()