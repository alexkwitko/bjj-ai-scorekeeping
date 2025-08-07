#!/usr/bin/env python3
import cv2
from pose_utils import count_fingers, detect_referee_arm_with_bracelet

print("🧪 Testing finger detection with FIXED thresholds...")
print("📸 Opening webcam...")

# Test webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

print("✅ Webcam opened successfully")
print("�� Instructions:")
print("   - Hold your hand clearly in front of the camera")
print("   - Try showing 1, 2, 3, or 4 fingers")
print("   - Press 'q' to quit")
print("   - Press 's' to take a single test")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame")
        break
    
    frame_count += 1
    
    # Test every 10 frames to avoid spam
    if frame_count % 10 == 0:
        print(f"\n--- Frame {frame_count} ---")
        
        # Test finger counting
        finger_counts = count_fingers(frame)
        if finger_counts:
            print(f"🖐️ Finger counts detected: {finger_counts}")
            print(f"   Max fingers: {max(finger_counts)}")
        else:
            print("👋 No fingers detected")
        
        # Test referee arm detection
        arm, confidence = detect_referee_arm_with_bracelet(frame)
        if arm:
            print(f"💪 Referee arm detected: {arm} (confidence: {confidence:.2f})")
        else:
            print("🤷 No referee arm detected")
    
    # Show the frame
    cv2.imshow('Finger Detection Test - Press Q to quit', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Single test
        print(f"\n🔍 SINGLE TEST:")
        finger_counts = count_fingers(frame)
        arm, confidence = detect_referee_arm_with_bracelet(frame)
        print(f"   Fingers: {finger_counts}")
        print(f"   Arm: {arm} (confidence: {confidence:.2f})")

cap.release()
cv2.destroyAllWindows()
print("✅ Test completed!")
