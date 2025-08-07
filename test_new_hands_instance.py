#!/usr/bin/env python3
"""
Test creating a new MediaPipe Hands instance vs using FingerCounter's instance
"""

import cv2
import mediapipe as mp
from pose_utils import finger_counter

def test_new_instance():
    """Create fresh MediaPipe instance like working test"""
    print("🔍 Testing Fresh MediaPipe Instance")
    print("=" * 50)
    
    # Create new instance exactly like working test
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.01,
        min_tracking_confidence=0.01,
        model_complexity=1
    )
    
    detection_count = 0
    test_frames = 10
    
    for i in range(test_frames):
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            continue
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            detection_count += 1
            print(f"   ✅ Frame {i+1}: {len(results.multi_hand_landmarks)} hands")
        else:
            print(f"   ❌ Frame {i+1}: No hands")
    
    hands.close()
    
    rate = detection_count / test_frames * 100
    print(f"   📊 Detection rate: {rate:.1f}%")
    return detection_count

def test_fingercounter_instance():
    """Use FingerCounter's existing instance"""
    print("\n🔍 Testing FingerCounter's Instance")
    print("=" * 50)
    
    detection_count = 0
    test_frames = 10
    
    for i in range(test_frames):
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            continue
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = finger_counter.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            detection_count += 1
            print(f"   ✅ Frame {i+1}: {len(results.multi_hand_landmarks)} hands")
        else:
            print(f"   ❌ Frame {i+1}: No hands")
    
    rate = detection_count / test_frames * 100
    print(f"   📊 Detection rate: {rate:.1f}%")
    return detection_count

def main():
    print("🧪 Comparing MediaPipe Instances")
    print("=" * 60)
    print("🖐️  Hold your hand in front of camera!")
    
    # Test fresh instance
    new_detections = test_new_instance()
    
    # Test FingerCounter's instance  
    fc_detections = test_fingercounter_instance()
    
    print(f"\n📊 COMPARISON")
    print("=" * 30)
    print(f"Fresh instance:       {new_detections}/10 detections")
    print(f"FingerCounter instance: {fc_detections}/10 detections")
    
    if new_detections > 0 and fc_detections == 0:
        print("\n🔍 ISSUE: Fresh instance works, FingerCounter's doesn't!")
        print("   Problem might be with FingerCounter's MediaPipe initialization")
    elif new_detections == 0 and fc_detections > 0:
        print("\n🔍 ISSUE: FingerCounter works, fresh instance doesn't!")
        print("   Problem might be with initialization method")
    elif new_detections > 0 and fc_detections > 0:
        print("\n✅ BOTH WORK: The issue is elsewhere in the pipeline")
    else:
        print("\n❌ NEITHER WORKS: Deeper MediaPipe issue")

if __name__ == "__main__":
    main()