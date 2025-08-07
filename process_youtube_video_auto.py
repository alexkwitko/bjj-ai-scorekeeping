#!/usr/bin/env python3
"""
Automatic YouTube Video Processor
Processes BJJ competition videos with no manual intervention
Uses timer detection when possible, otherwise cuts everything into segments
"""

import sys
import logging
from youtube_training_manager import get_youtube_training_manager

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def main():
    """Process YouTube video automatically"""
    
    # Default video (the one you specified)
    default_url = "https://www.youtube.com/watch?v=xZBMwn1OlLw"
    
    # Get URL from command line or use default
    if len(sys.argv) > 1:
        video_url = sys.argv[1]
    else:
        video_url = default_url
        print(f"Using default video: {video_url}")
    
    print("🤖 BJJ AI - Automatic Video Processor")
    print("=" * 50)
    print(f"🎬 Processing: {video_url}")
    print("⚡ No manual intervention required!")
    print()
    
    try:
        # Get YouTube training manager
        manager = get_youtube_training_manager()
        
        print("🚀 Starting automatic processing pipeline...")
        
        # Process video completely automatically
        result = manager.process_video_pipeline(video_url)
        
        if result['success']:
            print("✅ SUCCESS!")
            print(f"📹 Video: {result['title']}")
            print(f"🎬 Clips created: {result['clips_created']}")
            print(f"✂️ Cutting method: {result['cutting_method']}")
            
            if 'fight_segments_detected' in result and result['fight_segments_detected'] > 0:
                print(f"⏱️  Fight segments detected: {result['fight_segments_detected']}")
            
            print()
            print("📝 Next steps:")
            print("1. Start the Flask app: python app.py")
            print("2. Go to: http://127.0.0.1:5001/youtube_training")
            print("3. Label the clips for training data")
            print("4. Train the model with labeled data")
            
        else:
            print("❌ FAILED!")
            print(f"Error: {result['error']}")
            return 1
            
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())