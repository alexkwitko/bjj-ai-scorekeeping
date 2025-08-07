#!/usr/bin/env python3
"""
Test the improved FingerCounter with multiple attempts
"""

import cv2
from pose_utils import finger_counter

def test_improved_fingercounter():
    """Test improved FingerCounter multiple times"""
    print("🔍 Testing Improved FingerCounter")
    print("=" * 50)
    
    detection_count = 0
    test_attempts = 10
    
    for attempt in range(test_attempts):
        # Get fresh camera frame
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ No camera")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print(f"❌ Attempt {attempt+1}: No frame")
            continue
        
        # Test with improved FingerCounter
        result = finger_counter.count_fingers(frame)
        
        detected = result['hand_detected']
        hands_count = result['hands_count']
        
        if detected:
            detection_count += 1
            print(f"✅ Attempt {attempt+1}: {hands_count} hands detected")
        else:
            print(f"❌ Attempt {attempt+1}: No hands")
    
    detection_rate = detection_count / test_attempts * 100
    print(f"\n📊 Improved Results:")
    print(f"   Detections: {detection_count}/{test_attempts}")
    print(f"   Success rate: {detection_rate:.1f}%")
    
    return detection_count > 0

if __name__ == "__main__":
    print("🧪 Testing Improved FingerCounter with Multiple Attempts")
    print("=" * 60)
    print("🖐️  Hold your hand in front of camera!")
    
    success = test_improved_fingercounter()
    
    if success:
        print("\n🎉 IMPROVEMENT SUCCESSFUL!")
    else:
        print("\n❌ Still needs more work")