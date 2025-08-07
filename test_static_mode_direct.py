#!/usr/bin/env python3
"""
Test static_image_mode=True with direct MediaPipe
"""

import cv2
import mediapipe as mp

def test_static_mode_direct():
    """Test static image mode with direct MediaPipe"""
    print("🔍 Testing Static Mode with Direct MediaPipe")
    print("=" * 50)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,   # Static mode for single frames
        max_num_hands=2,
        min_detection_confidence=0.01,
        min_tracking_confidence=0.01,  # Ignored in static mode
        model_complexity=1
    )
    
    detection_count = 0
    test_frames = 10
    
    for i in range(test_frames):
        # Single frame capture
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
    print(f"   📊 Static Mode Detection rate: {rate:.1f}%")
    return detection_count > 0

def test_both_modes():
    """Compare static vs video mode with single frames"""
    print("\n🔍 Comparing Both Modes with Single Frames")
    print("=" * 50)
    
    # Static mode
    print("Testing static_image_mode=True...")
    static_detections = test_static_mode_direct()
    
    # Video mode with single frames
    print("\nTesting static_image_mode=False...")
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,  # Video mode
        max_num_hands=2,
        min_detection_confidence=0.01,
        min_tracking_confidence=0.01,
        model_complexity=1
    )
    
    video_detection_count = 0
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
            video_detection_count += 1
            print(f"   ✅ Frame {i+1}: {len(results.multi_hand_landmarks)} hands")
        else:
            print(f"   ❌ Frame {i+1}: No hands")
    
    hands.close()
    
    video_rate = video_detection_count / test_frames * 100
    print(f"   📊 Video Mode Detection rate: {video_rate:.1f}%")
    
    print(f"\n📊 COMPARISON")
    print(f"Static mode:  {static_detections}")
    print(f"Video mode:   {video_detection_count > 0}")
    
    return static_detections or video_detection_count > 0

if __name__ == "__main__":
    print("🧪 Testing Static Image Mode")
    print("=" * 60)
    print("🖐️  Hold your hand in front of camera!")
    
    success = test_both_modes()
    
    if success:
        print("\n✅ At least one mode works!")
    else:
        print("\n❌ Neither mode works with single frames")