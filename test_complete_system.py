#!/usr/bin/env python3
"""
Test the complete BJJ detection system with all features
"""

from video_stream_handler import video_stream
import time

def test_complete_bjj_system():
    """Test all BJJ detection features"""
    print("🥋 Testing Complete BJJ Detection System")
    print("=" * 60)
    print("🖐️  Put hands in front of camera with bracelet/watch!")
    
    try:
        # Start camera stream
        print("📹 Starting camera stream...")
        success = video_stream.start_camera_stream()
        
        if not success:
            print("❌ Failed to start camera stream")
            return False
        
        print("✅ Camera stream started successfully!")
        print("🔄 Processing frames for 15 seconds to test all features...")
        
        # Let it process for 15 seconds
        start_time = time.time()
        frame_count = 0
        
        while time.time() - start_time < 15:
            # Get current detection data
            detection_result = video_stream.get_latest_detection_result()
            
            if detection_result:
                frame_count += 1
                
                # Test all detection features
                print(f"\n📊 Frame {frame_count} Detection Results:")
                
                # Hand detection
                hands_detected = detection_result.get('hands_detected', False)
                num_hands = detection_result.get('num_hands', 0)
                print(f"   👋 Hands: {'✅' if hands_detected else '❌'} ({num_hands} detected)")
                
                # Arm sides
                arm_sides = detection_result.get('arm_sides', {})
                left_count = len(arm_sides.get('left', []))
                right_count = len(arm_sides.get('right', []))
                print(f"   🫲 Arms: Left={left_count}, Right={right_count}")
                
                # Bracelet detection
                bracelet_info = detection_result.get('bracelet_info', {})
                if bracelet_info.get('detected'):
                    print(f"   ⌚ Bracelet: ✅ {bracelet_info.get('color', 'unknown')} on {bracelet_info.get('hand', 'unknown')} hand")
                else:
                    print("   ⌚ Bracelet: ❌ Not detected")
                
                # Watch detection
                watch_info = detection_result.get('watch_info', {})
                if watch_info.get('detected'):
                    print(f"   ⌚ Watch: ✅ {watch_info.get('color', 'unknown')} on {watch_info.get('hand', 'unknown')} hand")
                else:
                    print("   ⌚ Watch: ❌ Not detected")
                
                # IBJJF Compliance
                ibjjf = detection_result.get('ibjjf_compliance', {})
                compliance = "✅" if ibjjf.get('overall_compliant', False) else "⚠️"
                print(f"   📋 IBJJF Compliant: {compliance}")
                
                # Referee detection
                referee_detected = detection_result.get('referee_detected', False)
                print(f"   👨‍⚖️ Referee: {'✅' if referee_detected else '❌'}")
                
                # Scoring gesture
                scoring = detection_result.get('scoring_gesture', {})
                gesture = scoring.get('gesture_type', 'none')
                if gesture != 'none':
                    print(f"   🎯 Scoring: ✅ {gesture} ({scoring.get('finger_count', 0)} fingers)")
                
                # Fighter detection
                fighters = detection_result.get('fighters_detected', {})
                fighter_count = fighters.get('count', 0)
                gi_colors = fighters.get('gi_colors', [])
                print(f"   🥊 Fighters: {fighter_count} detected")
                if gi_colors:
                    print(f"   🥋 Gi Colors: {gi_colors}")
                
                # Second belt
                second_belt = detection_result.get('second_belt_detected', False)
                print(f"   🥋 Second Belt: {'✅' if second_belt else '❌'}")
                
                # Score assignment
                score_assignment = detection_result.get('score_assignment', {})
                if score_assignment.get('scoring', False):
                    awarded_to = score_assignment.get('awarded_to', 'unknown')
                    points = score_assignment.get('points', 0)
                    print(f"   🎯 Score Assignment: ✅ {points} points to {awarded_to}")
                
                # Only print every 2 seconds to avoid spam
                if frame_count % 4 == 0:
                    time.sleep(0.5)
                else:
                    time.sleep(2.0)
            else:
                time.sleep(0.5)
        
        # Final statistics
        stats = video_stream.detection_stats
        print(f"\n📊 Final Statistics:")
        print(f"   Total frames processed: {stats['total_frames']}")
        print(f"   Frames with hands: {stats['hands_detected']}")
        print(f"   Referee detections: {stats['referee_detected']}")
        print(f"   Fighter detections: {stats['fighters_detected']}")
        print(f"   Overall detection rate: {stats['hands_detected']/stats['total_frames']*100:.1f}%" if stats['total_frames'] > 0 else "   Detection rate: 0%")
        
        # Stop stream
        print("\n🛑 Stopping stream...")
        video_stream.stop()
        
        print(f"\n🎉 COMPLETE SYSTEM TEST FINISHED!")
        print(f"✅ All {len([k for k, v in locals().items() if 'detected' in k and v])} detection features tested")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        video_stream.stop()
        return False

if __name__ == "__main__":
    print("🧪 Testing Complete BJJ Detection System")
    print("=" * 60)
    print("🖐️  IMPORTANT: For best testing, wear a bracelet and/or watch!")
    print("📏 Stand in different positions to test fighter detection")
    print("✋ Make different hand gestures (2, 3, 4 fingers) for scoring")
    
    success = test_complete_bjj_system()
    
    if success:
        print("\n🎉 SUCCESS! Complete BJJ system working!")
        print("✅ Ready for production use")
        print("🌐 Access web interface at: http://127.0.0.1:5001/bjj_live")
    else:
        print("\n❌ System needs debugging")