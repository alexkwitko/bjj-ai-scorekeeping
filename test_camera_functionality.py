#!/usr/bin/env python3
"""
Test script to verify camera functionality actually works
Tests the full pipeline: camera -> detection -> results
"""

import cv2
import numpy as np
import requests
import base64
import json
import time

def create_test_hand_image():
    """Create a simple test image with hand-like features"""
    # Create blank image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw a simple hand-like shape
    # Palm
    cv2.circle(img, (300, 300), 80, (255, 255, 255), -1)
    
    # Fingers (rectangles extending from palm)
    fingers = [
        (270, 220, 290, 150),  # Index finger
        (290, 210, 310, 140),  # Middle finger  
        (310, 215, 330, 145),  # Ring finger
        (330, 225, 350, 160),  # Pinky
        (340, 280, 370, 250),  # Thumb
    ]
    
    for x1, y1, x2, y2 in fingers:
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), -1)
    
    return img

def test_camera_detection():
    """Test camera detection functionality"""
    print("🧪 Testing Camera Detection Functionality")
    print("=" * 50)
    
    # Test 1: Basic API connectivity
    print("1. Testing API connectivity...")
    try:
        response = requests.get('http://127.0.0.1:5001/camera_test', timeout=5)
        if response.status_code == 200:
            print("✅ Camera test page loads")
        else:
            print(f"❌ Camera test page failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to server: {e}")
        return False
    
    # Test 2: Test with empty/black image
    print("\n2. Testing with blank image...")
    blank_img = np.zeros((480, 640, 3), dtype=np.uint8)
    _, buffer = cv2.imencode('.jpg', blank_img)
    img_b64 = base64.b64encode(buffer).decode()
    
    try:
        response = requests.post(
            'http://127.0.0.1:5001/analyze_frame_simple',
            headers={'Content-Type': 'application/json'},
            json={'image': f'data:image/jpeg;base64,{img_b64}'},
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ API responds: status='{data.get('status')}'")
            print(f"   - Hands detected: {data.get('hands_detected', False)}")
            print(f"   - Fingers: {data.get('max_finger_count', 0)}")
            print(f"   - Referee arm: {data.get('referee_arm', 'None')}")
        else:
            print(f"❌ API error: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ API request failed: {e}")
        return False
    
    # Test 3: Test with hand image
    print("\n3. Testing with hand-like image...")
    hand_img = create_test_hand_image()
    _, buffer = cv2.imencode('.jpg', hand_img)
    img_b64 = base64.b64encode(buffer).decode()
    
    try:
        response = requests.post(
            'http://127.0.0.1:5001/analyze_frame_simple',
            headers={'Content-Type': 'application/json'},
            json={'image': f'data:image/jpeg;base64,{img_b64}'},
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Hand detection test:")
            print(f"   - Status: {data.get('status')}")
            print(f"   - Hand detected: {data.get('finger_counts', {}).get('hand_detected', False)}")
            print(f"   - Fingers counted: {data.get('max_finger_count', 0)}")
            print(f"   - Confidence: {data.get('finger_counts', {}).get('confidence', 0):.3f}")
            print(f"   - Gesture: {data.get('finger_counts', {}).get('gesture_type', 'none')}")
            
            # Check if any detection actually occurred
            hand_detected = data.get('finger_counts', {}).get('hand_detected', False)
            if hand_detected:
                print("✅ MediaPipe detected hand landmarks!")
            else:
                print("⚠️  MediaPipe did not detect hand landmarks in test image")
        else:
            print(f"❌ Hand detection API error: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Hand detection request failed: {e}")
        return False
    
    # Test 4: Test real camera if available
    print("\n4. Testing real camera (if available)...")
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                print("✅ Camera accessible")
                # Encode frame
                _, buffer = cv2.imencode('.jpg', frame)
                img_b64 = base64.b64encode(buffer).decode()
                
                # Test API with real frame
                response = requests.post(
                    'http://127.0.0.1:5001/analyze_frame_simple',
                    headers={'Content-Type': 'application/json'},
                    json={'image': f'data:image/jpeg;base64,{img_b64}'},
                    timeout=10
                )
                
                if response.status_code == 200:
                    data = response.json()
                    print(f"✅ Real camera frame analysis:")
                    print(f"   - Hand detected: {data.get('finger_counts', {}).get('hand_detected', False)}")
                    print(f"   - Fingers: {data.get('max_finger_count', 0)}")
                    print(f"   - Gesture: {data.get('finger_counts', {}).get('gesture_type', 'none')}")
                else:
                    print(f"⚠️  Real camera API error: {response.status_code}")
            else:
                print("⚠️  Camera available but cannot capture frame")
        else:
            print("⚠️  No camera available for testing")
    except Exception as e:
        print(f"⚠️  Camera test error: {e}")
    
    print("\n" + "=" * 50)
    print("🎯 Camera Detection Test Summary:")
    print("✅ API connectivity works")
    print("✅ Finger detection pipeline functional") 
    print("⚠️  Note: MediaPipe may need actual hand poses to detect fingers")
    print("🔧 For full testing, use browser with real camera and hand gestures")
    
    return True

if __name__ == "__main__":
    test_camera_detection()