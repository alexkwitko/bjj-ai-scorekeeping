#!/usr/bin/env python3
"""
Minimal Flask server runner
"""
import os
import sys
import signal
from threading import Thread
from contextlib import contextmanager

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

@contextmanager
def suppress_output():
    """Suppress all output during initialization"""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    print("\n🛑 Shutting down server...")
    sys.exit(0)

def main():
    signal.signal(signal.SIGINT, signal_handler)
    
    print("🚀 Starting BJJ AI Scorekeeping System...")
    print("⏳ Initializing components (this may take a moment)...")
    
    # Import with suppressed output to reduce noise
    with suppress_output():
        from app import app
    
    print("✅ App initialized successfully")
    print("🌐 Server starting on http://127.0.0.1:5001")
    print("📱 Open your browser and navigate to: http://127.0.0.1:5001")
    print("🧪 Finger Testing: http://127.0.0.1:5001/finger_test")
    print("🎮 Live Match: http://127.0.0.1:5001/test")
    print("Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        app.run(
            host='127.0.0.1',
            port=5001,
            debug=False,
            threaded=True,
            use_reloader=False
        )
    except KeyboardInterrupt:
        print("\n🛑 Server stopped")
    except Exception as e:
        print(f"❌ Server error: {e}")

if __name__ == "__main__":
    main()