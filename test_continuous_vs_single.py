#!/usr/bin/env python3
"""
Test continuous video capture vs single frame captures
"""

import cv2
import mediapipe as mp
import time

def test_continuous_capture():
    """Test with continuous video capture like working test"""
    print("🔍 Testing Continuous Capture (Like Working Test)")
    print("=" * 50)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.01,
        min_tracking_confidence=0.01,
        model_complexity=1
    )
    
    # Keep video capture open throughout test
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return 0
    
    print("📹 Continuous capture - 10 frames...")
    
    detection_count = 0
    test_frames = 10
    
    for i in range(test_frames):
        ret, frame = cap.read()
        if not ret:
            continue
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            detection_count += 1
            print(f"   ✅ Frame {i+1}: {len(results.multi_hand_landmarks)} hands")
        else:
            print(f"   ❌ Frame {i+1}: No hands")
        
        time.sleep(0.1)  # Small delay like working test
    
    cap.release()
    hands.close()
    
    rate = detection_count / test_frames * 100
    print(f"   📊 Detection rate: {rate:.1f}%")
    return detection_count

def test_single_captures():
    """Test with single frame captures like Flask app"""
    print("\n🔍 Testing Single Captures (Like Flask App)")
    print("=" * 50)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.01,
        min_tracking_confidence=0.01,
        model_complexity=1
    )
    
    print("📸 Single captures - 10 frames...")
    
    detection_count = 0
    test_frames = 10
    
    for i in range(test_frames):
        # Open/close capture for each frame like Flask
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            continue
        
        ret, frame = cap.read()
        cap.release()  # Close immediately like Flask
        
        if not ret:
            continue
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            detection_count += 1
            print(f"   ✅ Frame {i+1}: {len(results.multi_hand_landmarks)} hands")
        else:
            print(f"   ❌ Frame {i+1}: No hands")
        
        time.sleep(0.1)
    
    hands.close()
    
    rate = detection_count / test_frames * 100
    print(f"   📊 Detection rate: {rate:.1f}%")
    return detection_count

def main():
    print("🧪 Testing Video Capture Methods")
    print("=" * 60)
    print("🖐️  Hold your hand in front of camera!")
    
    # Test continuous capture
    continuous_detections = test_continuous_capture()
    
    # Test single captures
    single_detections = test_single_captures()
    
    print(f"\n📊 COMPARISON")
    print("=" * 30)
    print(f"Continuous capture: {continuous_detections}/10 detections")
    print(f"Single captures:    {single_detections}/10 detections")
    
    if continuous_detections > 0 and single_detections == 0:
        print("\n🔍 FOUND THE ISSUE!")
        print("   Continuous video capture works, single captures don't")
        print("   Flask app should maintain video capture session")
    elif continuous_detections > single_detections:
        print("\n🔍 CONTINUOUS IS BETTER!")
        print("   Continuous capture has higher success rate")

if __name__ == "__main__":
    main()