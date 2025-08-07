#!/usr/bin/env python3

import cv2
from pose_utils import FingerCounter

def test_finger_debug():
    cap = cv2.VideoCapture(0)
    analyzer = FingerCounter()
    
    print("=== FINGER & BRACELET DEBUG TEST ===")
    print("Show different hand positions:")
    print("1. TIGHT FIST (should be 0 fingers)")
    print("2. FIST WITH THUMB UP (should be 1 finger)")  
    print("3. PEACE SIGN (should be 2 fingers)")
    print("4. THREE FINGERS (should be 3 fingers)")
    print("5. FOUR FINGERS (should be 4 fingers)")
    print("6. OPEN HAND (should be 5 fingers)")
    print("7. Wear a bracelet/watch to test bracelet detection")
    print("Press 'q' to quit")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        frame_count += 1
        
        # Only analyze every 10th frame to avoid spam
        if frame_count % 10 == 0:
            print(f"\n=== FRAME {frame_count} ===")
            
            # Count fingers
            finger_counts = analyzer.count_fingers(frame)
            
            if finger_counts:
                detected = max(finger_counts)
                print(f"🖐️ SYSTEM DETECTED: {detected} fingers")
            else:
                print("❌ No hands detected")
            
            # Check bracelet detection
            referee_arm, arm_confidence = analyzer.detect_referee_arm_with_bracelet(frame)
            
            if referee_arm:
                print(f"💪 BRACELET DETECTED: {referee_arm} arm (confidence: {arm_confidence:.3f})")
            else:
                print(f"❌ No bracelet detected (confidence: {arm_confidence:.3f})")
            
            print("-" * 50)
        
        # Show frame
        cv2.imshow('Finger Debug Test - Press Q to quit', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    test_finger_debug()