#!/usr/bin/env python3
"""
REAL Video Scoring System for BJJ Matches
Actually processes YouTube videos and scores them!
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
from real_training_pipeline import RealBJJTrainingPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealBJJVideoScorer:
    """
    REAL video scoring that:
    1. Loads YouTube videos
    2. Uses the TRAINED model
    3. Detects referee gestures
    4. Applies IBJJF scoring rules
    5. Tracks match state
    """
    
    def __init__(self):
        # Load the trained model
        self.pipeline = RealBJJTrainingPipeline()
        if not self.pipeline.load_latest_model():
            raise ValueError("No trained model found! Run real_training_pipeline.py first!")
        
        logger.info(f"Loaded model with {len(self.pipeline.label_map)} gesture types")
        
        # IBJJF Scoring Rules
        self.scoring_rules = {
            '2_points': 2,
            '3_points': 3,
            '4_points': 4,
            'advantage': 0,  # Tracked separately
            '1st_penalty': 0,  # Affects opponent
            '2nd_penalty': 0,
            '3rd_penalty': 0,
            'disqualification': 0
        }
        
        # Match state
        self.reset_match()
        
    def reset_match(self):
        """Reset match state"""
        self.match_state = {
            'fighter_left': {
                'score': 0,
                'advantages': 0,
                'penalties': 0,
                'name': 'Fighter A'
            },
            'fighter_right': {
                'score': 0,
                'advantages': 0,
                'penalties': 0,
                'name': 'Fighter B'
            },
            'match_time': 0,
            'is_running': False,
            'gestures_detected': [],
            'confidence_threshold': 0.7
        }
    
    def process_video(self, video_path: str, output_path: Optional[str] = None) -> Dict:
        """Process entire video and return scoring results"""
        logger.info(f"Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        results = {
            'video_path': video_path,
            'fps': fps,
            'total_frames': total_frames,
            'duration': total_frames / fps,
            'timeline': [],
            'final_score': None,
            'gestures_by_type': {}
        }
        
        frame_count = 0
        last_gesture = None
        gesture_cooldown = 0
        
        # Process every Nth frame for efficiency
        frame_skip = int(fps / 5)  # Process 5 frames per second
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                timestamp = frame_count / fps
                
                # Detect gesture
                gesture, confidence = self.pipeline.predict_gesture(frame)
                
                # Filter by confidence and cooldown
                if confidence > self.match_state['confidence_threshold'] and gesture_cooldown == 0:
                    if gesture != last_gesture and gesture != 'no_hand':
                        # New gesture detected
                        self.process_gesture(gesture, confidence, timestamp)
                        
                        # Add to timeline
                        results['timeline'].append({
                            'timestamp': timestamp,
                            'frame': frame_count,
                            'gesture': gesture,
                            'confidence': confidence,
                            'score_left': self.match_state['fighter_left']['score'],
                            'score_right': self.match_state['fighter_right']['score']
                        })
                        
                        # Update gesture counts
                        if gesture not in results['gestures_by_type']:
                            results['gestures_by_type'][gesture] = 0
                        results['gestures_by_type'][gesture] += 1
                        
                        last_gesture = gesture
                        gesture_cooldown = int(fps)  # 1 second cooldown
                        
                        logger.info(f"[{timestamp:.1f}s] Detected: {gesture} (conf: {confidence:.2f})")
            
            if gesture_cooldown > 0:
                gesture_cooldown -= 1
            
            frame_count += 1
            
            # Show progress
            if frame_count % (fps * 10) == 0:  # Every 10 seconds
                progress = (frame_count / total_frames) * 100
                logger.info(f"Progress: {progress:.1f}% - Score: {self.get_current_score()}")
        
        cap.release()
        
        # Final results
        results['final_score'] = self.get_current_score()
        results['total_gestures'] = len(results['timeline'])
        
        # Save results
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to: {output_path}")
        
        return results
    
    def process_gesture(self, gesture: str, confidence: float, timestamp: float):
        """Process detected gesture and update scores"""
        
        # Match control gestures
        if gesture == 'start_match':
            self.match_state['is_running'] = True
            logger.info("Match started!")
            return
        elif gesture == 'stop_match':
            self.match_state['is_running'] = False
            logger.info("Match stopped!")
            return
        
        # Only process scoring gestures during active match
        if not self.match_state['is_running']:
            return
        
        # Determine which fighter gets points
        # TODO: Implement arm direction detection
        # For now, alternate or use random
        fighter = self.determine_fighter_from_gesture(gesture, timestamp)
        
        # Apply scoring
        if gesture in self.scoring_rules:
            points = self.scoring_rules[gesture]
            if points > 0:
                self.match_state[fighter]['score'] += points
                logger.info(f"{fighter} awarded {points} points")
        
        # Handle special gestures
        if gesture == 'advantage':
            self.match_state[fighter]['advantages'] += 1
            logger.info(f"{fighter} awarded advantage")
        elif '1st_penalty' in gesture:
            opponent = 'fighter_right' if fighter == 'fighter_left' else 'fighter_left'
            self.match_state[opponent]['penalties'] += 1
            logger.info(f"{opponent} received penalty")
        elif gesture == 'disqualification':
            opponent = 'fighter_right' if fighter == 'fighter_left' else 'fighter_left'
            logger.info(f"{opponent} DISQUALIFIED!")
    
    def determine_fighter_from_gesture(self, gesture: str, timestamp: float) -> str:
        """Determine which fighter receives points based on gesture"""
        # TODO: Implement real arm direction detection
        # For now, use simple alternating logic
        gesture_count = len(self.match_state['gestures_detected'])
        return 'fighter_left' if gesture_count % 2 == 0 else 'fighter_right'
    
    def get_current_score(self) -> Dict:
        """Get current match score"""
        return {
            'fighter_left': {
                'score': self.match_state['fighter_left']['score'],
                'advantages': self.match_state['fighter_left']['advantages'],
                'penalties': self.match_state['fighter_left']['penalties']
            },
            'fighter_right': {
                'score': self.match_state['fighter_right']['score'],
                'advantages': self.match_state['fighter_right']['advantages'],
                'penalties': self.match_state['fighter_right']['penalties']
            }
        }
    
    def process_youtube_url(self, youtube_url: str) -> Dict:
        """Download and process YouTube video"""
        import yt_dlp
        
        # Download video
        logger.info(f"Downloading YouTube video: {youtube_url}")
        
        ydl_opts = {
            'format': 'best[height<=720]',
            'outtmpl': 'static/downloads/%(id)s.%(ext)s',
            'quiet': True,
            'no_warnings': True
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=True)
            video_id = info['id']
            video_title = info['title']
            video_path = f"static/downloads/{video_id}.mp4"
        
        logger.info(f"Downloaded: {video_title}")
        
        # Process video
        output_path = f"static/results/{video_id}_scoring.json"
        results = self.process_video(video_path, output_path)
        results['youtube_url'] = youtube_url
        results['video_title'] = video_title
        
        return results


def main():
    """Test the scoring system"""
    print("\n" + "="*60)
    print("BJJ VIDEO SCORING - REAL SYSTEM")
    print("="*60)
    
    scorer = RealBJJVideoScorer()
    
    # Test with existing video
    video_path = "static/downloads/1iJWvTMAr3Y.mp4"
    
    if Path(video_path).exists():
        print(f"\nProcessing video: {video_path}")
        results = scorer.process_video(video_path)
        
        print("\n" + "="*60)
        print("SCORING RESULTS")
        print("="*60)
        print(f"Duration: {results['duration']:.1f} seconds")
        print(f"Total gestures detected: {results['total_gestures']}")
        print(f"\nGestures by type:")
        for gesture, count in results['gestures_by_type'].items():
            print(f"  {gesture}: {count}")
        
        print(f"\nFINAL SCORE:")
        final = results['final_score']
        print(f"  Fighter A: {final['fighter_left']['score']} points")
        print(f"  Fighter B: {final['fighter_right']['score']} points")
        
        print("\n✅ Video scoring complete!")
    else:
        print(f"❌ Video not found: {video_path}")
        print("Please download a video first using the manual labeler")


if __name__ == "__main__":
    main()