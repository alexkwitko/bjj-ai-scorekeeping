#!/usr/bin/env python3
"""
Exact copy of the working test code that showed 90% detection
"""

import cv2
import mediapipe as mp
import time

def test_with_settings(confidence, complexity, name):
    """Test MediaPipe with specific settings - EXACT COPY"""
    print(f"\n🔧 Testing {name}")
    print(f"   Confidence: {confidence}, Complexity: {complexity}")
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=confidence,
        min_tracking_confidence=confidence,
        model_complexity=complexity
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return 0
    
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
        
        time.sleep(0.1)
    
    cap.release()
    hands.close()
    
    rate = detection_count / test_frames * 100
    print(f"   📊 Detection rate: {rate:.1f}%")
    return detection_count

def main():
    print("🧪 Running EXACT Copy of Working Test")
    print("=" * 60)
    print("🖐️  Put your hand in front of camera!")
    
    # Test the exact working configuration
    detections = test_with_settings(0.01, 1, "Ultra Low Confidence + Complex Model")
    
    if detections > 0:
        print(f"\n✅ SUCCESS: {detections}/10 detections")
    else:
        print(f"\n❌ FAILED: 0/10 detections")
        print("Something has changed in the environment!")

if __name__ == "__main__":
    main()