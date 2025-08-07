#!/usr/bin/env python3
"""
Test if MediaPipe needs multiple frames to warm up
"""

import cv2
import mediapipe as mp
import time

def test_warmup_frames():
    """Test MediaPipe detection over multiple frames to see warmup effect"""
    print("🔍 Testing MediaPipe Warmup Theory")
    print("=" * 50)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.01,
        min_tracking_confidence=0.01,
        model_complexity=1
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return
    
    print("📹 Testing 30 consecutive frames...")
    print("🖐️  Hold your hand steady in front of camera!")
    
    detection_timeline = []
    
    for frame_num in range(30):
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process
        results = hands.process(rgb_frame)
        
        # Check detection
        detected = results.multi_hand_landmarks is not None
        hands_count = len(results.multi_hand_landmarks) if detected else 0
        
        detection_timeline.append((frame_num + 1, detected, hands_count))
        
        status = "✅" if detected else "❌"
        print(f"{status} Frame {frame_num+1:2d}: {hands_count} hands")
        
        time.sleep(0.1)  # Small delay like real video
    
    cap.release()
    hands.close()
    
    # Analyze timeline
    total_frames = len(detection_timeline)
    detected_frames = sum(1 for _, detected, _ in detection_timeline if detected)
    
    print(f"\n📊 Timeline Analysis:")
    print(f"   Total frames: {total_frames}")
    print(f"   Detected frames: {detected_frames}")
    print(f"   Detection rate: {detected_frames/total_frames*100:.1f}%")
    
    # Find warmup point
    first_detection = next((frame for frame, detected, _ in detection_timeline if detected), None)
    if first_detection:
        print(f"   First detection: Frame {first_detection}")
        
        # Check consistency after warmup
        warmup_frames = detection_timeline[first_detection-1:]
        warmup_detected = sum(1 for _, detected, _ in warmup_frames if detected)
        warmup_rate = warmup_detected / len(warmup_frames) * 100
        print(f"   Post-warmup rate: {warmup_rate:.1f}% ({warmup_detected}/{len(warmup_frames)})")
    else:
        print("   ❌ Never detected hands")
    
    return detected_frames > 0

if __name__ == "__main__":
    test_warmup_frames()