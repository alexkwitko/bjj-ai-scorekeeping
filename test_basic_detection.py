#!/usr/bin/env python3
"""
Simple test for finger detection and arm detection
"""

import cv2
import numpy as np
from pose_utils import analyze_frame

def test_basic_detection():
    print("🧪 Testing Basic Detection System")
    print("=" * 50)
    
    # Test with a simple dummy image (black image)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    try:
        result = analyze_frame(test_image)
        print(f"✅ analyze_frame() works: {result}")
        
        # Check if we can access webcam for real test
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("📹 Camera detected - testing with real frame...")
            ret, frame = cap.read()
            if ret:
                result = analyze_frame(frame)
                print(f"📊 Real frame result: {result}")
            else:
                print("❌ Could not read from camera")
            cap.release()
        else:
            print("❌ No camera available for real test")
            
    except Exception as e:
        print(f"❌ Error in basic detection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_basic_detection()
