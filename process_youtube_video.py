#!/usr/bin/env python3
"""
Quick script to process the YouTube video for training data
Usage: python process_youtube_video.py
"""

import logging
from youtube_training_manager import initialize_youtube_training_manager

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Process the YouTube video"""
    # Initialize manager
    logger.info("🚀 Initializing YouTube training manager...")
    manager = initialize_youtube_training_manager()
    
    # The video URL you specified
    video_url = "https://www.youtube.com/watch?v=xZBMwn1OlLw"
    
    logger.info(f"📹 Processing video: {video_url}")
    
    # Process the video
    result = manager.process_video_pipeline(
        url=video_url,
        clip_duration=10  # 10 second clips
    )
    
    if result['success']:
        logger.info(f"✅ Success! Created {result['clips_created']} clips from '{result['title']}'")
        logger.info(f"📁 Video ID: {result['video_id']}")
        
        # Get statistics
        stats = manager.get_training_statistics()
        logger.info("📊 Current Statistics:")
        logger.info(f"   - Total videos: {stats['total_videos']}")
        logger.info(f"   - Total clips: {stats['total_clips']}")
        logger.info(f"   - Labeled clips: {stats['labeled_clips']}")
        logger.info(f"   - Unlabeled clips: {stats['total_clips'] - stats['labeled_clips']}")
        
        logger.info("\n🎯 Next Steps:")
        logger.info("1. Start the Flask app: python app.py")
        logger.info("2. Go to: http://127.0.0.1:5001/youtube_training")
        logger.info("3. Label the clips with referee gestures")
        logger.info("4. Train the ML model with: python train_control_gestures.py --retrain")
        
    else:
        logger.error(f"❌ Failed to process video: {result['error']}")
        
        # Check if it's already processed
        if "already in system" in result['error']:
            logger.info("🔄 Video already processed. Checking statistics...")
            stats = manager.get_training_statistics()
            logger.info("📊 Current Statistics:")
            logger.info(f"   - Total videos: {stats['total_videos']}")
            logger.info(f"   - Total clips: {stats['total_clips']}")
            logger.info(f"   - Labeled clips: {stats['labeled_clips']}")
            
            unlabeled = stats['total_clips'] - stats['labeled_clips']
            if unlabeled > 0:
                logger.info(f"   - 🏷️  {unlabeled} clips need labeling!")
                logger.info("📹 Go to: http://127.0.0.1:5001/youtube_training")
            else:
                logger.info("✅ All clips are labeled!")

if __name__ == "__main__":
    main()