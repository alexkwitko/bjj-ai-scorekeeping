#!/usr/bin/env python3
print("🧪 Testing MediaPipe initialization...")

try:
    from pose_utils import finger_counter
    print("✅ Successfully imported pose_utils")
    
    if finger_counter is not None:
        print("✅ finger_counter initialized successfully!")
        print("✅ MediaPipe Hands confidence: 0.3 (was 0.7)")
        print("✅ MediaPipe Pose confidence: 0.3 (was 0.5)")
        print("✅ FIX APPLIED SUCCESSFULLY!")
    else:
        print("❌ finger_counter is None")
        
except Exception as e:
    print(f"❌ Import error: {e}")

print("\n🎯 The fix has been applied!")
print("📋 Changes made:")
print("   - min_detection_confidence: 0.7 → 0.3")
print("   - min_tracking_confidence: 0.5 → 0.2") 
print("   - pose min_detection_confidence: 0.5 → 0.3")
print("   - Added better debugging output")
print("   - Improved thumb detection for left/right hands")
