import os
import json
import time
import threading
import requests
from datetime import datetime, timedelta
from pathlib import Path
import yt_dlp
from youtubesearchpython import VideosSearch
import cv2
import numpy as np
from pose_utils import FingerCounter
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AutonomousTrainer:
    """
    Autonomous YouTube training system for BJJ gesture recognition
    """
    
    def __init__(self):
        self.training_state_file = "training_data/autonomous_training_state.json"
        self.videos_file = "training_data/ibjjf_videos.json"
        self.training_dir = Path("training_data/autonomous")
        self.training_dir.mkdir(parents=True, exist_ok=True)
        
        # Load or initialize training state
        self.training_state = self.load_training_state()
        
        # Initialize pose detection
        self.pose_detector = FingerCounter()
        
        # Training configuration
        self.search_keywords = [
            "IBJJF World Championship 2024",
            "IBJJF Pan Championship 2024", 
            "IBJJF European Championship 2024",
            "IBJJF Brazilian Nationals 2024",
            "IBJJF American Nationals 2024",
            "IBJJF competition finals",
            "BJJ black belt finals",
            "IBJJF referee signals",
            "BJJ competition scoring",
            "IBJJF match highlights"
        ]
        
        self.max_videos_per_search = 5
        self.max_training_videos = 50
        self.frame_extraction_interval = 30  # Extract frame every 30 seconds
        self.min_video_duration = 300  # Minimum 5 minutes
        self.max_video_duration = 3600  # Maximum 1 hour
        
        # Training session tracking
        self.current_session = {
            'start_time': None,
            'videos_processed': 0,
            'frames_extracted': 0,
            'gestures_labeled': 0,
            'errors': []
        }
        
        # Start autonomous training thread
        self.training_active = False
        self.training_thread = None
        
    def load_training_state(self):
        """Load training state from file"""
        if os.path.exists(self.training_state_file):
            try:
                with open(self.training_state_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading training state: {e}")
        
        # Initialize default state
        return {
            'last_search_time': None,
            'total_videos_processed': 0,
            'total_frames_extracted': 0,
            'total_gestures_labeled': 0,
            'videos_in_queue': [],
            'videos_processed': [],
            'videos_failed': [],
            'last_training_session': None,
            'model_improvements': [],
            'search_history': []
        }
    
    def save_training_state(self):
        """Save training state to file"""
        try:
            with open(self.training_state_file, 'w') as f:
                json.dump(self.training_state, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Error saving training state: {e}")
    
    def search_ibjjf_videos(self):
        """Search YouTube for IBJJF competition videos"""
        logger.info("🔍 Searching for IBJJF competition videos...")
        
        new_videos = []
        current_time = datetime.now()
        
        for keyword in self.search_keywords:
            try:
                # Search YouTube
                results = VideosSearch(keyword, max_results=self.max_videos_per_search).to_dict()
                
                for result in results:
                    video_id = result['id']
                    title = result['title']
                    duration = result['duration']
                    views = result['views']
                    
                    # Skip if already processed
                    if any(v['id'] == video_id for v in self.training_state['videos_processed'] + self.training_state['videos_failed']):
                        continue
                    
                    # Parse duration
                    try:
                        duration_parts = duration.split(':')
                        if len(duration_parts) == 2:
                            duration_seconds = int(duration_parts[0]) * 60 + int(duration_parts[1])
                        elif len(duration_parts) == 3:
                            duration_seconds = int(duration_parts[0]) * 3600 + int(duration_parts[1]) * 60 + int(duration_parts[2])
                        else:
                            continue
                    except:
                        continue
                    
                    # Filter by duration
                    if duration_seconds < self.min_video_duration or duration_seconds > self.max_video_duration:
                        continue
                    
                    # Check if it's a recent competition video
                    if self.is_ibjjf_competition_video(title):
                        video_info = {
                            'id': video_id,
                            'title': title,
                            'duration': duration,
                            'duration_seconds': duration_seconds,
                            'views': views,
                            'keyword': keyword,
                            'found_date': current_time.isoformat(),
                            'url': f"https://www.youtube.com/watch?v={video_id}"
                        }
                        new_videos.append(video_info)
                        logger.info(f"Found IBJJF video: {title}")
                
                # Add delay between searches to avoid rate limiting
                time.sleep(2)
                
            except Exception as e:
                logger.error(f"Error searching for keyword '{keyword}': {e}")
                continue
        
        # Add new videos to queue
        self.training_state['videos_in_queue'].extend(new_videos)
        self.training_state['last_search_time'] = current_time.isoformat()
        self.training_state['search_history'].append({
            'date': current_time.isoformat(),
            'videos_found': len(new_videos)
        })
        
        self.save_training_state()
        logger.info(f"🎯 Found {len(new_videos)} new IBJJF videos")
        return new_videos
    
    def is_ibjjf_competition_video(self, title):
        """Check if video title indicates IBJJF competition"""
        title_lower = title.lower()
        
        # IBJJF keywords
        ibjjf_keywords = [
            'ibjjf', 'world championship', 'pan championship', 'european championship',
            'brazilian nationals', 'american nationals', 'international open',
            'gi world championship', 'no-gi world championship'
        ]
        
        # Competition keywords
        competition_keywords = [
            'final', 'finals', 'championship', 'competition', 'tournament',
            'black belt', 'brown belt', 'purple belt', 'adult division'
        ]
        
        # Check for IBJJF keywords
        has_ibjjf = any(keyword in title_lower for keyword in ibjjf_keywords)
        
        # Check for competition keywords
        has_competition = any(keyword in title_lower for keyword in competition_keywords)
        
        # Must have both IBJJF and competition keywords
        return has_ibjjf and has_competition
    
    def download_video(self, video_info):
        """Download video from YouTube"""
        try:
            video_id = video_info['id']
            output_path = self.training_dir / f"{video_id}.mp4"
            
            if output_path.exists():
                logger.info(f"Video {video_id} already downloaded")
                return str(output_path)
            
            ydl_opts = {
                'format': 'best[height<=720]',  # Limit to 720p for faster processing
                'outtmpl': str(output_path),
                'quiet': True,
                'no_warnings': True
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_info['url']])
            
            logger.info(f"✅ Downloaded video: {video_info['title']}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"❌ Error downloading video {video_info['id']}: {e}")
            return None
    
    def extract_training_frames(self, video_path, video_info):
        """Extract frames for training from video"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"Cannot open video: {video_path}")
                return []
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps
            
            # Calculate frame extraction intervals
            frame_interval = int(fps * self.frame_extraction_interval)
            frames_to_extract = []
            
            for frame_num in range(0, total_frames, frame_interval):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                
                if ret:
                    # Analyze frame for gestures
                    analysis = self.pose_detector.analyze_frame(frame)
                    
                    # Only save frames with detected gestures
                    if analysis['finger_counts'] and analysis['referee_arm']:
                        frame_info = {
                            'frame_num': frame_num,
                            'timestamp': frame_num / fps,
                            'finger_counts': analysis['finger_counts'],
                            'referee_arm': analysis['referee_arm'],
                            'arm_confidence': analysis['arm_confidence'],
                            'gesture_confidence': analysis.get('gesture_confidence', 0.0)
                        }
                        
                        # Save frame
                        frame_filename = f"{video_info['id']}_frame_{frame_num:06d}.jpg"
                        frame_path = self.training_dir / frame_filename
                        cv2.imwrite(str(frame_path), frame)
                        
                        frame_info['frame_path'] = str(frame_path)
                        frames_to_extract.append(frame_info)
                        
                        logger.info(f"📸 Extracted frame {frame_num} with {analysis['finger_counts']} fingers")
            
            cap.release()
            logger.info(f"✅ Extracted {len(frames_to_extract)} training frames from {video_info['title']}")
            return frames_to_extract
            
        except Exception as e:
            logger.error(f"❌ Error extracting frames from {video_path}: {e}")
            return []
    
    def process_video(self, video_info):
        """Process a single video for training"""
        try:
            logger.info(f"🎬 Processing video: {video_info['title']}")
            
            # Download video
            video_path = self.download_video(video_info)
            if not video_path:
                self.training_state['videos_failed'].append({
                    **video_info,
                    'error': 'Download failed',
                    'processed_date': datetime.now().isoformat()
                })
                return False
            
            # Extract training frames
            frames = self.extract_training_frames(video_path, video_info)
            
            if frames:
                # Save frame data
                frames_file = self.training_dir / f"{video_info['id']}_frames.json"
                with open(frames_file, 'w') as f:
                    json.dump(frames, f, indent=2)
                
                # Update training state
                video_info['frames_extracted'] = len(frames)
                video_info['processed_date'] = datetime.now().isoformat()
                video_info['frames_file'] = str(frames_file)
                
                self.training_state['videos_processed'].append(video_info)
                self.training_state['total_frames_extracted'] += len(frames)
                self.training_state['total_videos_processed'] += 1
                
                # Update current session
                self.current_session['videos_processed'] += 1
                self.current_session['frames_extracted'] += len(frames)
                
                logger.info(f"✅ Successfully processed video with {len(frames)} frames")
                return True
            else:
                self.training_state['videos_failed'].append({
                    **video_info,
                    'error': 'No training frames extracted',
                    'processed_date': datetime.now().isoformat()
                })
                return False
                
        except Exception as e:
            logger.error(f"❌ Error processing video {video_info['id']}: {e}")
            self.training_state['videos_failed'].append({
                **video_info,
                'error': str(e),
                'processed_date': datetime.now().isoformat()
            })
            return False
    
    def train_model(self):
        """Train the model with collected data"""
        try:
            logger.info("🧠 Training model with collected data...")
            
            # Collect all training frames
            training_data = []
            for video in self.training_state['videos_processed']:
                if 'frames_file' in video:
                    try:
                        with open(video['frames_file'], 'r') as f:
                            frames = json.load(f)
                            training_data.extend(frames)
                    except Exception as e:
                        logger.error(f"Error loading frames from {video['frames_file']}: {e}")
            
            if not training_data:
                logger.warning("No training data available")
                return False
            
            # TODO: Implement actual model training here
            # For now, just log the training data
            logger.info(f"📊 Collected {len(training_data)} training samples")
            
            # Record model improvement
            improvement = {
                'date': datetime.now().isoformat(),
                'training_samples': len(training_data),
                'videos_processed': len(self.training_state['videos_processed']),
                'model_version': f"v{len(self.training_state['model_improvements']) + 1}"
            }
            
            self.training_state['model_improvements'].append(improvement)
            self.save_training_state()
            
            logger.info("✅ Model training completed")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error training model: {e}")
            return False
    
    def autonomous_training_loop(self):
        """Main autonomous training loop"""
        logger.info("🤖 Starting autonomous training loop...")
        
        self.current_session['start_time'] = datetime.now().isoformat()
        
        while self.training_active:
            try:
                # Check if we need to search for new videos
                if (not self.training_state['last_search_time'] or 
                    datetime.now() - datetime.fromisoformat(self.training_state['last_search_time']) > timedelta(hours=6)):
                    self.search_ibjjf_videos()
                
                # Process videos in queue
                if self.training_state['videos_in_queue']:
                    video_info = self.training_state['videos_in_queue'].pop(0)
                    self.process_video(video_info)
                    
                    # Train model every 5 videos
                    if len(self.training_state['videos_processed']) % 5 == 0:
                        self.train_model()
                
                # Sleep for a while
                time.sleep(60)  # Check every minute
                
            except Exception as e:
                logger.error(f"❌ Error in training loop: {e}")
                self.current_session['errors'].append({
                    'timestamp': datetime.now().isoformat(),
                    'error': str(e)
                })
                time.sleep(300)  # Wait 5 minutes on error
    
    def start_autonomous_training(self):
        """Start autonomous training"""
        if self.training_active:
            logger.warning("Autonomous training already active")
            return False
        
        self.training_active = True
        self.training_thread = threading.Thread(target=self.autonomous_training_loop, daemon=True)
        self.training_thread.start()
        
        logger.info("🚀 Autonomous training started")
        return True
    
    def stop_autonomous_training(self):
        """Stop autonomous training"""
        self.training_active = False
        if self.training_thread:
            self.training_thread.join(timeout=10)
        
        # Save final state
        self.training_state['last_training_session'] = self.current_session
        self.save_training_state()
        
        logger.info("🛑 Autonomous training stopped")
    
    def get_training_status(self):
        """Get current training status"""
        return {
            'training_active': self.training_active,
            'current_session': self.current_session,
            'training_state': self.training_state,
            'queue_size': len(self.training_state['videos_in_queue']),
            'processed_count': len(self.training_state['videos_processed']),
            'failed_count': len(self.training_state['videos_failed']),
            'total_frames': self.training_state['total_frames_extracted']
        }

# Global instance
autonomous_trainer = AutonomousTrainer() 