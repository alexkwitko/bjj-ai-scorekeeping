#!/usr/bin/env python3
"""
Visual test to see MediaPipe hand detection in real-time
"""

import cv2
import mediapipe as mp
import numpy as np

def test_hands_visual():
    """Visual test of MediaPipe hands with ultra-low confidence"""
    print("🖐️  Visual MediaPipe Hands Test")
    print("Hold your hand in front of camera. Press 'q' to quit.")
    
    # Initialize MediaPipe with ultra-low confidence
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.01,  # ULTRA LOW
        min_tracking_confidence=0.01,   # ULTRA LOW
        model_complexity=0  # Fastest model
    )
    
    mp_drawing = mp.solutions.drawing_utils
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No camera")
        return
    
    frame_count = 0
    detection_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process
        results = hands.process(rgb_frame)
        
        # Draw results
        if results.multi_hand_landmarks:
            detection_count += 1
            num_hands = len(results.multi_hand_landmarks)
            
            # Draw landmarks
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Status
            cv2.putText(frame, f"✅ HANDS: {num_hands}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "❌ NO HANDS", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Stats
        detection_rate = detection_count / frame_count * 100 if frame_count > 0 else 0
        cv2.putText(frame, f"Detection: {detection_rate:.1f}%", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('MediaPipe Hands Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nResults: {detection_count}/{frame_count} frames ({detection_rate:.1f}%)")

if __name__ == "__main__":
    test_hands_visual()