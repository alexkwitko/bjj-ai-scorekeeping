#!/usr/bin/env python3
"""
Direct MediaPipe test to see if hands detection works at all
"""

import cv2
import mediapipe as mp
import numpy as np

def test_mediapipe_direct():
    """Test MediaPipe directly without our wrapper"""
    print("🔍 Testing MediaPipe Hands Detection Directly")
    print("=" * 50)
    
    # Initialize MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.05,  # Very low threshold
        min_tracking_confidence=0.05,   # Very low threshold
        model_complexity=1
    )
    
    print(f"✅ MediaPipe initialized with confidence: 0.05")
    
    # Test with camera if available
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ No camera available")
            return False
        
        print("📷 Camera opened, testing detection...")
        print("🖐️  Hold your hand in front of the camera")
        print("📱 Press 'q' to quit, 's' to save a test frame")
        
        frame_count = 0
        detection_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = hands.process(rgb_frame)
            
            # Check detection
            if results.multi_hand_landmarks:
                detection_count += 1
                num_hands = len(results.multi_hand_landmarks)
                cv2.putText(frame, f"HANDS DETECTED: {num_hands}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Draw landmarks
                mp_drawing = mp.solutions.drawing_utils
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                print(f"✅ Frame {frame_count}: Detected {num_hands} hands")
            else:
                cv2.putText(frame, "NO HANDS", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('MediaPipe Hands Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save frame for debugging
                cv2.imwrite(f'debug_frame_{frame_count}.jpg', frame)
                print(f"💾 Saved debug_frame_{frame_count}.jpg")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n📊 Detection Statistics:")
        print(f"   Total frames: {frame_count}")
        print(f"   Frames with hands: {detection_count}")
        print(f"   Detection rate: {detection_count/frame_count*100:.1f}%")
        
        if detection_count > 0:
            print("✅ MediaPipe can detect hands!")
            return True
        else:
            print("❌ MediaPipe never detected hands")
            return False
            
    except Exception as e:
        print(f"❌ Camera test failed: {e}")
        return False

if __name__ == "__main__":
    test_mediapipe_direct()