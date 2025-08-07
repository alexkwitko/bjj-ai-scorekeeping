#!/usr/bin/env python3
"""
Non-interactive MediaPipe test - just capture a few frames and report
"""

import cv2
import mediapipe as mp
import time

def test_mediapipe_frames():
    """Test MediaPipe on 20 frames without window"""
    print("🔍 Non-interactive MediaPipe Test")
    print("=" * 50)
    
    # Initialize MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.05,
        min_tracking_confidence=0.05,
        model_complexity=1
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return False
    
    print("📷 Capturing 20 frames...")
    print("🖐️  Please hold your hand in front of the camera now!")
    
    detection_count = 0
    total_frames = 20
    
    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"❌ Failed to capture frame {frame_num}")
            continue
        
        # Give MediaPipe time to warm up
        if frame_num < 5:
            time.sleep(0.2)
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process
        results = hands.process(rgb_frame)
        
        # Check detection
        if results.multi_hand_landmarks:
            detection_count += 1
            num_hands = len(results.multi_hand_landmarks)
            print(f"✅ Frame {frame_num+1}: {num_hands} hands detected")
        else:
            print(f"❌ Frame {frame_num+1}: No hands")
        
        time.sleep(0.1)  # Small delay between frames
    
    cap.release()
    
    detection_rate = detection_count / total_frames * 100
    print(f"\n📊 Results:")
    print(f"   Total frames: {total_frames}")
    print(f"   Frames with hands: {detection_count}")
    print(f"   Detection rate: {detection_rate:.1f}%")
    
    return detection_count > 0

if __name__ == "__main__":
    test_mediapipe_frames()