#!/usr/bin/env python3
"""
Direct comparison between working MediaPipe and FingerCounter class
"""

import cv2
import mediapipe as mp
from pose_utils import finger_counter

def test_working_mediapipe():
    """Test with exact working settings"""
    print("🔍 Testing Working MediaPipe Configuration")
    print("=" * 50)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.01,  # EXACT WORKING SETTINGS
        min_tracking_confidence=0.01,
        model_complexity=1
    )
    
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return False, "No camera frame"
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    detected = results.multi_hand_landmarks is not None
    hands_count = len(results.multi_hand_landmarks) if detected else 0
    
    hands.close()
    
    print(f"✅ Working MediaPipe: {detected}, hands={hands_count}")
    return detected, frame

def test_fingercounter_class():
    """Test FingerCounter class with same frame"""
    print("\n🔍 Testing FingerCounter Class")
    print("=" * 50)
    
    # Check actual settings used by FingerCounter
    print(f"FingerCounter hand_confidence: {finger_counter.hand_confidence}")
    print(f"FingerCounter type: {type(finger_counter.hands)}")
    
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return False, "No camera frame"
    
    result = finger_counter.count_fingers(frame)
    detected = result['hand_detected']
    hands_count = result['hands_count']
    
    print(f"✅ FingerCounter: {detected}, hands={hands_count}")
    print(f"   Full result keys: {list(result.keys())}")
    return detected, frame

def debug_fingercounter_processing():
    """Debug the FingerCounter processing step by step"""
    print("\n🔍 Debug FingerCounter Processing")
    print("=" * 50)
    
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return False
    
    print(f"1. Frame shape: {frame.shape}")
    
    # Step 1: RGB conversion (same as FingerCounter)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    print(f"2. RGB frame shape: {rgb_frame.shape}")
    
    # Step 2: Use FingerCounter's exact hands instance
    print("3. Processing with FingerCounter's hands instance...")
    results = finger_counter.hands.process(rgb_frame)
    print(f"4. Results type: {type(results)}")
    print(f"5. multi_hand_landmarks: {results.multi_hand_landmarks}")
    
    if results.multi_hand_landmarks:
        print(f"   Found {len(results.multi_hand_landmarks)} hands!")
        return True
    else:
        print("   No hands found")
        return False

def main():
    print("🧪 FingerCounter vs Direct MediaPipe Comparison")
    print("=" * 60)
    
    # Test 1: Working MediaPipe
    working_detected, test_frame = test_working_mediapipe()
    
    # Test 2: FingerCounter class
    fc_detected, _ = test_fingercounter_class()
    
    # Test 3: Debug FingerCounter step by step
    debug_result = debug_fingercounter_processing()
    
    print(f"\n📊 COMPARISON RESULTS")
    print("=" * 30)
    print(f"Working MediaPipe: {'✅' if working_detected else '❌'}")
    print(f"FingerCounter class: {'✅' if fc_detected else '❌'}")
    print(f"FingerCounter debug: {'✅' if debug_result else '❌'}")
    
    if working_detected and not fc_detected:
        print("\n🔍 ISSUE: Working MediaPipe succeeds but FingerCounter fails!")
        print("   Problem likely in FingerCounter class implementation")
    elif working_detected and fc_detected:
        print("\n✅ BOTH WORK! The issue might be elsewhere in the pipeline")
    elif not working_detected:
        print("\n⚠️  Neither works - camera/lighting issue?")

if __name__ == "__main__":
    main()