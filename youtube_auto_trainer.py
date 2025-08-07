#!/usr/bin/env python3
"""
YouTube Auto-Training System for BJJ Gesture Recognition
Downloads videos, extracts frames, and automatically labels them for training
"""

import os
import cv2
import numpy as np
import json
import shutil
from datetime import datetime
import subprocess
import mediapipe as mp
from pose_utils import FingerCounter
from utils import handle_youtube
from training_videos import get_all_videos

class YouTubeAutoTrainer:
    def __init__(self):
        self.download_folder = 'gesture_data/youtube_downloads'
        self.frames_folder = 'gesture_data/frames'
        self.labels_folder = 'gesture_data/labels'
        self.training_log = 'gesture_data/training_log.json'
        
        # Create directories
        os.makedirs(self.download_folder, exist_ok=True)
        os.makedirs(self.frames_folder, exist_ok=True)
        os.makedirs(self.labels_folder, exist_ok=True)
        
        # Initialize pose analyzer for auto-labeling
        self.pose_analyzer = FingerCounter()
        
        # Training log to track processed videos
        self.log = self._load_training_log()
        
        print("✅ YouTube Auto-Trainer initialized")
    
    def _load_training_log(self):
        """Load training log to track processed videos"""
        if os.path.exists(self.training_log):
            with open(self.training_log, 'r') as f:
                return json.load(f)
        return {'processed_videos': [], 'training_sessions': []}
    
    def _save_training_log(self):
        """Save training log"""
        with open(self.training_log, 'w') as f:
            json.dump(self.log, f, indent=2)
    
    def download_training_video(self, video_url, video_title, expected_gestures):
        """Download a single training video"""
        try:
            print(f"📥 Downloading: {video_title}")
            
            # Create safe filename
            safe_title = "".join(c for c in video_title if c.isalnum() or c in (' ', '-', '_')).strip()
            safe_title = safe_title.replace(' ', '_')[:50]
            
            # Download video
            video_filename = handle_youtube(video_url, safe_title)
            
            if video_filename:
                # Log successful download
                video_info = {
                    'url': video_url,
                    'title': video_title,
                    'filename': video_filename,
                    'expected_gestures': expected_gestures,
                    'downloaded_at': datetime.now().isoformat(),
                    'processed': False
                }
                
                self.log['processed_videos'].append(video_info)
                self._save_training_log()
                
                print(f"✅ Downloaded: {video_filename}")
                return video_filename
            else:
                print(f"❌ Failed to download: {video_title}")
                return None
                
        except Exception as e:
            print(f"❌ Error downloading {video_title}: {e}")
            return None
    
    def download_all_training_videos(self):
        """Download all videos from training_videos.py"""
        all_videos = get_all_videos()
        downloaded_count = 0
        
        print(f"📥 Starting download of {sum(len(videos) for videos in all_videos.values())} training videos...")
        
        for category, videos in all_videos.items():
            print(f"\n📂 Category: {category}")
            
            for video in videos:
                # Check if already downloaded
                already_downloaded = any(
                    v['url'] == video['url'] for v in self.log['processed_videos']
                )
                
                if already_downloaded:
                    print(f"⏭️  Skipping (already downloaded): {video['title']}")
                    continue
                
                filename = self.download_training_video(
                    video['url'], 
                    video['title'], 
                    video['gestures']
                )
                
                if filename:
                    downloaded_count += 1
        
        print(f"\n🎉 Downloaded {downloaded_count} new training videos!")
        return downloaded_count
    
    def extract_and_label_frames(self, video_filename, expected_gestures, frames_per_second=2):
        """Extract frames from video and auto-label them"""
        try:
            video_path = os.path.join('gesture_data/videos', video_filename)
            
            if not os.path.exists(video_path):
                print(f"❌ Video file not found: {video_path}")
                return 0
            
            print(f"🎬 Processing video: {video_filename}")
            
            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"❌ Cannot open video: {video_path}")
                return 0
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps
            
            print(f"📊 Video stats: {duration:.1f}s, {fps:.1f} FPS, {total_frames} frames")
            
            # Calculate frame sampling interval
            frame_interval = int(fps / frames_per_second)
            
            extracted_count = 0
            labeled_count = 0
            frame_number = 0
            
            # Create gesture folders
            for gesture in expected_gestures:
                gesture_folder = os.path.join(self.frames_folder, gesture)
                os.makedirs(gesture_folder, exist_ok=True)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Sample frames at specified interval
                if frame_number % frame_interval == 0:
                    # Auto-label the frame
                    detected_gesture, confidence = self._auto_label_frame(frame, expected_gestures)
                    
                    if detected_gesture and confidence > 0.3:  # Minimum confidence threshold
                        # Save frame to appropriate gesture folder
                        timestamp = frame_number / fps
                        frame_filename = f"{video_filename}_{timestamp:.2f}s_{confidence:.3f}.jpg"
                        frame_path = os.path.join(self.frames_folder, detected_gesture, frame_filename)
                        
                        cv2.imwrite(frame_path, frame)
                        labeled_count += 1
                        
                        # Create label file with metadata
                        label_data = {
                            'source_video': video_filename,
                            'timestamp': timestamp,
                            'detected_gesture': detected_gesture,
                            'confidence': confidence,
                            'expected_gestures': expected_gestures,
                            'frame_size': frame.shape[:2],
                            'labeled_at': datetime.now().isoformat()
                        }
                        
                        label_filename = frame_filename.replace('.jpg', '.json')
                        label_path = os.path.join(self.labels_folder, label_filename)
                        
                        with open(label_path, 'w') as f:
                            json.dump(label_data, f, indent=2)
                    
                    extracted_count += 1
                
                frame_number += 1
            
            cap.release()
            
            print(f"✅ Extracted {extracted_count} frames, labeled {labeled_count} frames")
            return labeled_count
            
        except Exception as e:
            print(f"❌ Error processing video {video_filename}: {e}")
            return 0
    
    def _auto_label_frame(self, frame, expected_gestures):
        """Automatically label a frame based on detected gestures"""
        try:
            # Analyze frame for finger counting and arm detection
            analysis = self.pose_analyzer.analyze_frame(frame)
            
            if not analysis:
                return None, 0.0
            
            finger_counts = analysis.get('finger_counts', [])
            referee_arm = analysis.get('referee_arm')
            arm_confidence = analysis.get('arm_confidence', 0.0)
            
            if not finger_counts:
                return None, 0.0
            
            max_fingers = max(finger_counts)
            
            # Map finger count to gesture labels
            gesture_mapping = {
                1: '1_finger',
                2: '2_finger', 
                3: '3_finger',
                4: '4_finger',
                0: 'advantage'  # Fist could be advantage gesture
            }
            
            detected_gesture = gesture_mapping.get(max_fingers)
            
            # Check if detected gesture is in expected gestures
            if detected_gesture and detected_gesture in expected_gestures:
                # Base confidence on finger detection quality
                finger_confidence = 0.8 if max_fingers > 0 else 0.5
                
                # Boost confidence if arm is detected (more complete gesture)
                if referee_arm and arm_confidence > 0.2:
                    finger_confidence = min(1.0, finger_confidence + arm_confidence)
                    # Also label with arm information
                    arm_gesture = f"{referee_arm}_arm"
                    if arm_gesture in expected_gestures:
                        return arm_gesture, finger_confidence
                
                return detected_gesture, finger_confidence
            
            # Check for match control gestures (harder to detect automatically)
            control_gestures = ['combate', 'pause', 'stop', 'restart']
            for gesture in control_gestures:
                if gesture in expected_gestures:
                    # For control gestures, use lower confidence and rely on expected gestures
                    return gesture, 0.4
            
            return None, 0.0
            
        except Exception as e:
            print(f"❌ Error auto-labeling frame: {e}")
            return None, 0.0
    
    def process_all_downloaded_videos(self):
        """Process all downloaded videos for frame extraction and labeling"""
        unprocessed_videos = [
            v for v in self.log['processed_videos'] 
            if not v.get('processed', False)
        ]
        
        if not unprocessed_videos:
            print("✅ No unprocessed videos found")
            return 0
        
        print(f"🎬 Processing {len(unprocessed_videos)} unprocessed videos...")
        
        total_labeled_frames = 0
        
        for video_info in unprocessed_videos:
            labeled_frames = self.extract_and_label_frames(
                video_info['filename'],
                video_info['expected_gestures']
            )
            
            total_labeled_frames += labeled_frames
            
            # Mark as processed
            video_info['processed'] = True
            video_info['labeled_frames'] = labeled_frames
            video_info['processed_at'] = datetime.now().isoformat()
        
        # Save updated log
        self._save_training_log()
        
        print(f"🎉 Processing complete! Total labeled frames: {total_labeled_frames}")
        return total_labeled_frames
    
    def run_full_auto_training(self):
        """Complete auto-training pipeline: download -> extract -> label"""
        print("🚀 Starting full auto-training pipeline...")
        
        # Step 1: Download all training videos
        downloaded_count = self.download_all_training_videos()
        
        # Step 2: Process all downloaded videos
        labeled_frames = self.process_all_downloaded_videos()
        
        # Step 3: Create training session log
        session_info = {
            'session_id': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'downloaded_videos': downloaded_count,
            'labeled_frames': labeled_frames,
            'completed_at': datetime.now().isoformat()
        }
        
        self.log['training_sessions'].append(session_info)
        self._save_training_log()
        
        print(f"\n🎉 AUTO-TRAINING COMPLETE!")
        print(f"   📥 Downloaded: {downloaded_count} videos")
        print(f"   🏷️  Labeled: {labeled_frames} frames")
        print(f"   📊 Ready for ML training!")
        
        return session_info
    
    def get_training_stats(self):
        """Get statistics about training data"""
        stats = {
            'total_videos': len(self.log['processed_videos']),
            'processed_videos': len([v for v in self.log['processed_videos'] if v.get('processed', False)]),
            'total_training_sessions': len(self.log['training_sessions']),
            'gesture_counts': {}
        }
        
        # Count frames per gesture
        if os.path.exists(self.frames_folder):
            for gesture_folder in os.listdir(self.frames_folder):
                gesture_path = os.path.join(self.frames_folder, gesture_folder)
                if os.path.isdir(gesture_path):
                    frame_count = len([f for f in os.listdir(gesture_path) if f.endswith('.jpg')])
                    stats['gesture_counts'][gesture_folder] = frame_count
        
        return stats

# Global instance
auto_trainer = YouTubeAutoTrainer()

def run_auto_training():
    """Run the complete auto-training pipeline"""
    return auto_trainer.run_full_auto_training()

def get_auto_training_stats():
    """Get auto-training statistics"""
    return auto_trainer.get_training_stats()

if __name__ == '__main__':
    # Run auto-training when executed directly
    print("🤖 YouTube Auto-Trainer")
    print("=" * 50)
    
    # Show current stats
    stats = auto_trainer.get_training_stats()
    print(f"📊 Current Stats:")
    print(f"   Videos: {stats['processed_videos']}/{stats['total_videos']}")
    print(f"   Gestures: {sum(stats['gesture_counts'].values())} frames")
    print()
    
    # Run full pipeline
    result = auto_trainer.run_full_auto_training()
    
    print("\n" + "=" * 50)
    print("🎯 Auto-training pipeline completed!")