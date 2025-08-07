#!/usr/bin/env python3
"""
Test the new continuous video system directly
"""

from video_stream_handler import video_stream
import time

def test_continuous_system():
    """Test continuous video system with camera"""
    print("🧪 Testing Continuous Video System")
    print("=" * 50)
    
    try:
        # Start camera stream
        print("📹 Starting camera stream...")
        success = video_stream.start_camera_stream()
        
        if not success:
            print("❌ Failed to start camera stream")
            return False
        
        print("✅ Camera stream started successfully!")
        print("🔄 Processing frames for 10 seconds...")
        
        # Let it process for 10 seconds
        start_time = time.time()
        frame_count = 0
        detection_count = 0
        
        while time.time() - start_time < 10:
            # Get current detection data
            detection_result = video_stream.get_latest_detection_result()
            stats = video_stream.detection_stats
            
            if detection_result:
                frame_count += 1
                if detection_result.get('hands_detected'):
                    detection_count += 1
                    hands = detection_result.get('num_hands', 0)
                    print(f"✅ Frame {frame_count}: {hands} hands detected")
                else:
                    print(f"❌ Frame {frame_count}: No hands")
            
            time.sleep(0.5)  # Check every 500ms
        
        # Final statistics
        print(f"\n📊 Final Statistics:")
        print(f"   Total frames processed: {stats['total_frames']}")
        print(f"   Frames with hands: {stats['hands_detected']}")
        print(f"   Detection rate: {stats['hands_detected']/stats['total_frames']*100:.1f}%" if stats['total_frames'] > 0 else "   Detection rate: 0%")
        
        # Stop stream
        print("\n🛑 Stopping stream...")
        video_stream.stop()
        
        success_rate = detection_count / frame_count * 100 if frame_count > 0 else 0
        print(f"✅ Test completed! Success rate: {success_rate:.1f}%")
        
        return detection_count > 0
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        video_stream.stop()
        return False

def test_basic_functionality():
    """Test basic video stream functionality"""
    print("\n🧪 Testing Basic Functionality")
    print("=" * 50)
    
    try:
        # Test initialization
        print("1. Video stream handler initialized:", video_stream is not None)
        
        # Test MediaPipe components
        print("2. MediaPipe hands initialized:", video_stream.hands is not None)
        print("3. MediaPipe pose initialized:", video_stream.pose is not None)
        
        # Test statistics
        print("4. Initial statistics:", video_stream.detection_stats)
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing New Continuous Video System")
    print("=" * 60)
    print("🖐️  Hold your hand in front of the camera during the test!")
    
    # Test basic functionality first
    basic_ok = test_basic_functionality()
    
    if basic_ok:
        # Test continuous processing
        continuous_ok = test_continuous_system()
        
        if continuous_ok:
            print("\n🎉 SUCCESS! Continuous video system works!")
            print("✅ The Flask app should now detect hands properly")
        else:
            print("\n⚠️ Continuous system needs debugging")
    else:
        print("\n❌ Basic functionality issues detected")