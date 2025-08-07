#!/usr/bin/env python3
"""
Test YouTube video processing with the complete BJJ detection system
"""

from video_stream_handler import video_stream
import time

def test_youtube_processing():
    """Test YouTube video processing"""
    print("🎥 Testing YouTube Video Processing")
    print("=" * 60)
    
    # Sample BJJ match YouTube URLs (you can replace with actual URLs)
    test_urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",  # Sample URL (Rick Roll for testing)
        # Add actual BJJ match URLs here for real testing
    ]
    
    try:
        for url in test_urls:
            print(f"\n📺 Testing URL: {url}")
            
            # Start YouTube stream
            print("🔄 Starting YouTube stream...")
            success = video_stream.start_youtube_stream(url)
            
            if not success:
                print(f"❌ Failed to start YouTube stream: {url}")
                continue
            
            print("✅ YouTube stream started successfully!")
            print("🔄 Processing YouTube frames for 10 seconds...")
            
            # Let it process for 10 seconds
            start_time = time.time()
            frame_count = 0
            detection_count = 0
            
            while time.time() - start_time < 10:
                # Get current detection data
                detection_result = video_stream.get_latest_detection_result()
                
                if detection_result:
                    frame_count += 1
                    
                    # Check for detections
                    hands_detected = detection_result.get('hands_detected', False)
                    referee_detected = detection_result.get('referee_detected', False)
                    fighters_count = detection_result.get('fighters_detected', {}).get('count', 0)
                    
                    if hands_detected:
                        detection_count += 1
                        num_hands = detection_result.get('num_hands', 0)
                        print(f"   ✅ Frame {frame_count}: {num_hands} hands detected")
                        
                        # Show additional detections
                        if referee_detected:
                            print(f"      👨‍⚖️ Referee detected")
                        if fighters_count > 0:
                            print(f"      🥊 {fighters_count} fighters detected")
                        
                        # Show scoring gestures
                        scoring = detection_result.get('scoring_gesture', {})
                        if scoring.get('gesture_type', 'none') != 'none':
                            gesture = scoring.get('gesture_type')
                            print(f"      🎯 Scoring gesture: {gesture}")
                    
                time.sleep(0.5)
            
            # Statistics for this URL
            stats = video_stream.detection_stats
            print(f"\n📊 YouTube Processing Results:")
            print(f"   Total frames: {stats['total_frames']}")
            print(f"   Hands detected: {stats['hands_detected']}")
            print(f"   Referee detected: {stats['referee_detected']}")
            print(f"   Detection rate: {stats['hands_detected']/stats['total_frames']*100:.1f}%" if stats['total_frames'] > 0 else "   Detection rate: 0%")
            
            # Stop stream
            video_stream.stop()
            time.sleep(2)  # Brief pause between tests
        
        return True
        
    except Exception as e:
        print(f"❌ YouTube test failed: {e}")
        video_stream.stop()
        return False

def test_youtube_api_only():
    """Test just the YouTube URL processing without full detection"""
    print("\n🔧 Testing YouTube API Integration")
    print("=" * 50)
    
    try:
        import yt_dlp
        
        # Test URL extraction
        test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        
        ydl_opts = {
            'format': 'best[height<=720]',
            'quiet': True
        }
        
        print(f"📺 Testing URL extraction: {test_url}")
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(test_url, download=False)
            video_url = info['url']
            title = info.get('title', 'Unknown')
            duration = info.get('duration', 0)
        
        print(f"✅ YouTube API working:")
        print(f"   Title: {title}")
        print(f"   Duration: {duration} seconds")
        print(f"   Stream URL extracted: {len(video_url)} characters")
        
        return True
        
    except ImportError:
        print("❌ yt-dlp not available - YouTube processing disabled")
        return False
    except Exception as e:
        print(f"❌ YouTube API test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing YouTube Video Processing")
    print("=" * 60)
    
    # Test API first
    api_works = test_youtube_api_only()
    
    if api_works:
        # Test full processing
        print("\n" + "=" * 60)
        success = test_youtube_processing()
        
        if success:
            print("\n🎉 SUCCESS! YouTube processing working!")
            print("✅ Can process BJJ matches from YouTube URLs")
        else:
            print("\n⚠️ YouTube processing needs debugging")
    else:
        print("\n⚠️ YouTube API not available - install yt-dlp for YouTube support")
    
    print("\n🌐 Access web interface at: http://127.0.0.1:5001/bjj_live")
    print("📺 Use the YouTube URL input to test with real BJJ matches")