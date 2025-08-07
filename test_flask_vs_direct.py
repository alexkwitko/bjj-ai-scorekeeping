#!/usr/bin/env python3
"""
Compare Flask image processing pipeline vs direct MediaPipe test
"""

import cv2
import mediapipe as mp
import numpy as np
import base64
import json
from pose_utils import finger_counter, analyze_frame

def test_direct_mediapipe():
    """Test MediaPipe exactly like debug_mediapipe.py"""
    print("🔍 Direct MediaPipe Test (like working script)")
    print("=" * 50)
    
    # Initialize MediaPipe exactly like debug script
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.05,  # Same as debug script
        min_tracking_confidence=0.05,   # Same as debug script
        model_complexity=1
    )
    
    # Get one camera frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return False
        
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ No frame")
        return False
    
    # Process exactly like debug script
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    detected = results.multi_hand_landmarks is not None
    num_hands = len(results.multi_hand_landmarks) if detected else 0
    
    print(f"✅ Direct MediaPipe: Detected={detected}, Hands={num_hands}")
    return detected, frame

def test_pose_utils():
    """Test using pose_utils like Flask app"""
    print("\n🔍 Pose Utils Test (like Flask app)")
    print("=" * 50)
    
    # Get one camera frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return False
        
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ No frame")
        return False
    
    # Process using pose_utils like Flask app
    result = finger_counter.count_fingers(frame)
    
    detected = result['hand_detected']
    hands = result['hands_count']
    
    print(f"✅ Pose Utils: Detected={detected}, Hands={hands}")
    print(f"   Full result: {json.dumps(result, indent=2)}")
    return detected

def test_flask_pipeline():
    """Test complete Flask pipeline simulation"""
    print("\n🔍 Flask Pipeline Test (complete simulation)")
    print("=" * 50)
    
    # Get one camera frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return False
        
    ret, original_frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ No frame")
        return False
    
    # Simulate Flask pipeline: encode -> decode -> analyze
    print("1. Encoding frame to base64 (like browser)...")
    _, buffer = cv2.imencode('.jpg', original_frame)
    encoded_frame = base64.b64encode(buffer).decode('utf-8')
    
    print("2. Decoding from base64 (like Flask)...")
    # Simulate Flask decoding
    image_bytes = base64.b64decode(encoded_frame)
    nparr = np.frombuffer(image_bytes, np.uint8)
    decoded_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    print(f"3. Original shape: {original_frame.shape}, Decoded shape: {decoded_frame.shape}")
    
    # Check if frames are identical
    frames_equal = np.array_equal(original_frame, decoded_frame)
    print(f"4. Frames equal: {frames_equal}")
    
    if not frames_equal:
        diff = cv2.absdiff(original_frame, decoded_frame)
        max_diff = np.max(diff)
        print(f"   Max pixel difference: {max_diff}")
    
    print("5. Analyzing decoded frame with pose_utils...")
    result = analyze_frame(decoded_frame)
    
    detected = result['finger_counts']['hand_detected']
    hands = result['finger_counts']['hands_count']
    
    print(f"✅ Flask Pipeline: Detected={detected}, Hands={hands}")
    return detected

def main():
    print("🧪 Testing MediaPipe Detection Differences")
    print("=" * 60)
    
    # Test 1: Direct MediaPipe (working)
    direct_detected, test_frame = test_direct_mediapipe()
    
    # Test 2: Pose Utils (broken?)
    utils_detected = test_pose_utils()
    
    # Test 3: Full Flask pipeline (most broken?)
    flask_detected = test_flask_pipeline()
    
    print("\n📊 SUMMARY")
    print("=" * 30)
    print(f"Direct MediaPipe: {'✅ WORKS' if direct_detected else '❌ FAILS'}")
    print(f"Pose Utils:       {'✅ WORKS' if utils_detected else '❌ FAILS'}")  
    print(f"Flask Pipeline:   {'✅ WORKS' if flask_detected else '❌ FAILS'}")
    
    if direct_detected and not utils_detected:
        print("\n🔍 ISSUE: Direct MediaPipe works but pose_utils fails!")
        print("   Problem likely in FingerCounter class initialization or settings")
    
    if utils_detected and not flask_detected:
        print("\n🔍 ISSUE: Pose utils work but Flask pipeline fails!")
        print("   Problem likely in base64 encoding/decoding")
    
    if not direct_detected:
        print("\n⚠️  Camera/MediaPipe issue - no hands detected at all")

if __name__ == "__main__":
    main()