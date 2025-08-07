#!/usr/bin/env python3
"""
Test MediaPipe with various settings to find working configuration
"""

import cv2
import mediapipe as mp
import time

def test_with_settings(confidence, complexity, name):
    """Test MediaPipe with specific settings"""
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
    print("🧪 Testing MediaPipe with Different Settings")
    print("=" * 60)
    print("🖐️  Please put your hand in front of camera during tests!")
    
    # Test configurations from most permissive to most strict
    configs = [
        (0.01, 0, "Ultra Low Confidence + Simple Model"),
        (0.01, 1, "Ultra Low Confidence + Complex Model"), 
        (0.05, 0, "Low Confidence + Simple Model"),
        (0.05, 1, "Low Confidence + Complex Model"),
        (0.1, 0, "Medium Confidence + Simple Model"),
        (0.1, 1, "Medium Confidence + Complex Model"),
        (0.3, 1, "High Confidence + Complex Model"),
        (0.5, 1, "Default Settings"),
    ]
    
    results = []
    for confidence, complexity, name in configs:
        detections = test_with_settings(confidence, complexity, name)
        results.append((name, detections))
        time.sleep(0.5)  # Brief pause between tests
    
    print(f"\n📊 FINAL RESULTS")
    print("=" * 40)
    for name, detections in results:
        status = "✅ WORKS" if detections > 0 else "❌ FAILS"
        print(f"{status} {name}: {detections}/10 detections")
    
    working = [r for r in results if r[1] > 0]
    if working:
        best = max(working, key=lambda x: x[1])
        print(f"\n🏆 Best performing: {best[0]} with {best[1]}/10 detections")
    else:
        print("\n❌ NO CONFIGURATION WORKED - MediaPipe may have a deeper issue")

if __name__ == "__main__":
    main()