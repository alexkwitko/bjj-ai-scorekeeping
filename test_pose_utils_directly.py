#!/usr/bin/env python3
"""
Test pose_utils directly to see what's going wrong
"""

import cv2
import numpy as np
from pose_utils import finger_counter, analyze_frame
import json

def test_pose_utils_direct():
    """Test pose_utils components directly"""
    print("🔍 Testing pose_utils directly")
    print("=" * 50)
    
    # Check if global finger_counter exists
    print(f"1. Global finger_counter: {finger_counter}")
    print(f"   Type: {type(finger_counter)}")
    
    if finger_counter is None:
        print("❌ finger_counter is None - that's the problem!")
        return False
    
    # Create a simple test image
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    print(f"2. Test frame created: {frame.shape}")
    
    # Test count_fingers method directly
    print("3. Testing count_fingers method...")
    try:
        result = finger_counter.count_fingers(frame)
        print(f"✅ count_fingers returned: {type(result)}")
        print(f"   Keys: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
        print(f"   hand_detected: {result.get('hand_detected', 'KEY_MISSING')}")
        print(f"   fingers: {result.get('fingers', 'KEY_MISSING')}")
    except Exception as e:
        print(f"❌ count_fingers failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test analyze_frame function
    print("\n4. Testing global analyze_frame function...")
    try:
        result = analyze_frame(frame)
        print(f"✅ analyze_frame returned: {type(result)}")
        print(f"   Keys: {list(result.keys())}")
        print(f"   finger_counts type: {type(result.get('finger_counts'))}")
        
        if isinstance(result.get('finger_counts'), dict):
            print("✅ finger_counts is dict (correct format)")
        else:
            print("❌ finger_counts is list (old format - means exception occurred)")
            
    except Exception as e:
        print(f"❌ analyze_frame failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test with real camera
    print("\n5. Testing with real camera frame...")
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, camera_frame = cap.read()
            cap.release()
            
            if ret:
                print("📷 Got camera frame")
                result = analyze_frame(camera_frame)
                print(f"   finger_counts: {result.get('finger_counts', {})}")
                print(f"   hand_detected: {result.get('finger_counts', {}).get('hand_detected', False)}")
            else:
                print("❌ Failed to capture camera frame")
        else:
            print("⚠️  No camera available")
    except Exception as e:
        print(f"⚠️  Camera test error: {e}")

if __name__ == "__main__":
    test_pose_utils_direct()