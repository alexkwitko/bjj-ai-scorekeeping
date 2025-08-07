#!/usr/bin/env python3
"""
Test the fixed FingerCounter with static_image_mode=True
"""

import cv2
from pose_utils import finger_counter

def test_static_mode_fingercounter():
    """Test FingerCounter with static image mode"""
    print("🔍 Testing FingerCounter with Static Image Mode")
    print("=" * 50)
    
    detection_count = 0
    test_attempts = 10
    
    for attempt in range(test_attempts):
        # Single frame capture like Flask app
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ No camera")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print(f"❌ Attempt {attempt+1}: No frame")
            continue
        
        # Test with fixed FingerCounter (static mode)
        result = finger_counter.count_fingers(frame)
        
        detected = result['hand_detected']
        hands_count = result['hands_count']
        
        if detected:
            detection_count += 1
            print(f"✅ Attempt {attempt+1}: {hands_count} hands detected")
        else:
            print(f"❌ Attempt {attempt+1}: No hands")
    
    detection_rate = detection_count / test_attempts * 100
    print(f"\n📊 Static Mode Results:")
    print(f"   Detections: {detection_count}/{test_attempts}")
    print(f"   Success rate: {detection_rate:.1f}%")
    
    return detection_count > 0

def test_flask_pipeline_simulation():
    """Test complete Flask pipeline with static mode"""
    print("\n🔍 Testing Complete Flask Pipeline Simulation")
    print("=" * 50)
    
    import base64
    import numpy as np
    from pose_utils import analyze_frame
    
    detection_count = 0
    test_attempts = 5
    
    for attempt in range(test_attempts):
        # Get camera frame
        cap = cv2.VideoCapture(0)
        ret, original_frame = cap.read()
        cap.release()
        
        if not ret:
            continue
        
        # Simulate Flask pipeline: encode -> decode -> analyze
        _, buffer = cv2.imencode('.jpg', original_frame)
        encoded_frame = base64.b64encode(buffer).decode('utf-8')
        
        # Decode (like Flask endpoint)
        image_bytes = base64.b64decode(encoded_frame)
        nparr = np.frombuffer(image_bytes, np.uint8)
        decoded_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Analyze with Flask function
        result = analyze_frame(decoded_frame)
        
        detected = result['finger_counts']['hand_detected']
        hands_count = result['finger_counts']['hands_count']
        
        if detected:
            detection_count += 1
            print(f"✅ Flask Test {attempt+1}: {hands_count} hands detected")
        else:
            print(f"❌ Flask Test {attempt+1}: No hands")
    
    detection_rate = detection_count / test_attempts * 100
    print(f"\n📊 Flask Pipeline Results:")
    print(f"   Detections: {detection_count}/{test_attempts}")
    print(f"   Success rate: {detection_rate:.1f}%")
    
    return detection_count > 0

if __name__ == "__main__":
    print("🧪 Testing Fixed FingerCounter with Static Mode")
    print("=" * 60)
    print("🖐️  Hold your hand in front of camera!")
    
    # Test static mode FingerCounter
    static_success = test_static_mode_fingercounter()
    
    # Test complete Flask simulation
    flask_success = test_flask_pipeline_simulation()
    
    print(f"\n🎯 FINAL RESULTS")
    print("=" * 30)
    print(f"Static Mode FingerCounter: {'✅ WORKS' if static_success else '❌ FAILS'}")
    print(f"Flask Pipeline Simulation: {'✅ WORKS' if flask_success else '❌ FAILS'}")
    
    if static_success and flask_success:
        print(f"\n🎉 SUCCESS! Flask app should now work!")
    elif static_success:
        print(f"\n🔧 FingerCounter fixed, but Flask pipeline needs work")
    else:
        print(f"\n❌ Still need to debug further")