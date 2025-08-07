#!/usr/bin/env python3
"""
IBJJF YouTube Video Analyzer and Training System
Searches for IBJJF open videos, analyzes referee gestures, and trains the model
Handles crowded environments with multiple people and referees
"""

import yt_dlp
import cv2
import numpy as np
import mediapipe as mp
import json
from pathlib import Path
from datetime import datetime
import subprocess
from typing import List, Dict, Tuple, Optional
import requests
from collections import defaultdict

class IBJJFYouTubeSearcher:
    """Search and find IBJJF competition videos on YouTube"""
    
    # IBJJF official channels and known good sources
    IBJJF_CHANNELS = [
        "IBJJF",
        "FloGrappling", 
        "BJJ Fanatics",
        "Gracie Barra",
        "ATOS Jiu-Jitsu"
    ]
    
    # Search queries for finding IBJJF content
    SEARCH_QUERIES = [
        "IBJJF Worlds 2024 finals",
        "IBJJF Worlds 2023 finals", 
        "IBJJF Pan Championship 2024",
        "IBJJF European Championship 2024",
        "IBJJF referee signals tutorial",
        "BJJ referee hand signals IBJJF",
        "IBJJF scoring system referee",
        "IBJJF referee training video",
        "IBJJF black belt finals referee",
        "IBJJF championship mat 1",
        "IBJJF championship mat 2",
        "IBJJF championship mat 3",
        "IBJJF open weight finals",
        "IBJJF absolute division finals"
    ]
    
    # Known good training videos
    KNOWN_TRAINING_VIDEOS = [
        "https://www.youtube.com/watch?v=_m_ZyPQZflM",  # User provided - 8+ hours
        "https://www.youtube.com/watch?v=GH-J03mguNY",
        "https://www.youtube.com/watch?v=bHdCAPDMZo0",
        "https://www.youtube.com/watch?v=qle3rbCM0HM"
    ]
    
    def __init__(self):
        self.found_videos = []
        self.video_metadata = {}
        
    def search_ibjjf_videos(self, max_videos=20):
        """Search YouTube for IBJJF competition videos"""
        print("🔍 Searching for IBJJF videos on YouTube...")
        
        all_videos = []
        
        # Add known good videos first
        all_videos.extend(self.KNOWN_TRAINING_VIDEOS)
        
        # Search for more videos
        for query in self.SEARCH_QUERIES:
            if len(all_videos) >= max_videos:
                break
                
            print(f"  Searching: {query}")
            
            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
                'extract_flat': True,
                'playlistend': 5,  # Get top 5 results per search
                'default_search': f'ytsearch5:{query}'
            }
            
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(query, download=False)
                    
                    if 'entries' in info:
                        for entry in info['entries']:
                            if entry and 'id' in entry:
                                video_url = f"https://www.youtube.com/watch?v={entry['id']}"
                                
                                # Store metadata
                                self.video_metadata[video_url] = {
                                    'title': entry.get('title', 'Unknown'),
                                    'duration': entry.get('duration', 0),
                                    'channel': entry.get('channel', 'Unknown'),
                                    'view_count': entry.get('view_count', 0)
                                }
                                
                                # Filter for likely competition videos
                                if self._is_competition_video(entry):
                                    all_videos.append(video_url)
                                    
            except Exception as e:
                print(f"    Error searching: {e}")
                continue
        
        # Remove duplicates
        self.found_videos = list(set(all_videos))[:max_videos]
        
        print(f"✅ Found {len(self.found_videos)} IBJJF videos")
        return self.found_videos
    
    def _is_competition_video(self, video_info):
        """Check if video is likely a competition video"""
        title = video_info.get('title', '').lower()
        duration = video_info.get('duration', 0)
        
        # Competition videos are usually longer than 10 minutes
        if duration < 600:
            return False
            
        # Check for competition keywords
        competition_keywords = ['final', 'championship', 'worlds', 'pan', 'european', 
                               'mat', 'division', 'bracket', 'semifinal', 'quarter']
        
        return any(keyword in title for keyword in competition_keywords)


class MainRefereeIsolator:
    """Isolate the main referee from crowd and other officials"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_holistic = mp.solutions.holistic
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        
    def find_main_referee(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Find the main referee in a crowded frame
        Returns bounding box and confidence for the main referee
        """
        height, width = frame.shape[:2]
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect all people using pose detection
        results = self.holistic.process(rgb_frame)
        
        if not results.pose_landmarks:
            return None
            
        # Analyze pose to identify referee characteristics
        referee_info = self._analyze_for_referee(results, frame)
        
        if referee_info['is_referee']:
            # Create bounding box around referee
            landmarks = results.pose_landmarks.landmark
            
            # Get min/max coordinates
            x_coords = [lm.x for lm in landmarks if lm.visibility > 0.5]
            y_coords = [lm.y for lm in landmarks if lm.visibility > 0.5]
            
            if x_coords and y_coords:
                margin = 0.1  # 10% margin
                
                x_min = max(0, min(x_coords) - margin)
                x_max = min(1, max(x_coords) + margin)
                y_min = max(0, min(y_coords) - margin)
                y_max = min(1, max(y_coords) + margin)
                
                return {
                    'bbox': {
                        'x': int(x_min * width),
                        'y': int(y_min * height),
                        'width': int((x_max - x_min) * width),
                        'height': int((y_max - y_min) * height)
                    },
                    'confidence': referee_info['confidence'],
                    'pose_landmarks': landmarks,
                    'is_standing': referee_info['is_standing'],
                    'arm_raised': referee_info['arm_raised']
                }
        
        return None
    
    def _analyze_for_referee(self, results, frame) -> Dict:
        """
        Analyze pose to determine if person is likely a referee
        Referees typically:
        - Stand upright (not grappling)
        - Have arms free (not engaged)
        - Wear different clothing (not gi)
        - Are in central position
        """
        if not results.pose_landmarks:
            return {'is_referee': False, 'confidence': 0.0}
            
        landmarks = results.pose_landmarks.landmark
        
        # Check if person is standing
        is_standing = self._is_standing(landmarks)
        
        # Check if arms are raised (signaling)
        arm_raised = self._has_raised_arm(landmarks)
        
        # Check clothing (referees wear different attire)
        is_referee_clothing = self._check_referee_clothing(frame, landmarks)
        
        # Calculate confidence
        confidence = 0.0
        if is_standing:
            confidence += 0.4
        if arm_raised:
            confidence += 0.3
        if is_referee_clothing:
            confidence += 0.3
            
        return {
            'is_referee': confidence > 0.5,
            'confidence': confidence,
            'is_standing': is_standing,
            'arm_raised': arm_raised,
            'referee_clothing': is_referee_clothing
        }
    
    def _is_standing(self, landmarks) -> bool:
        """Check if person is in standing position"""
        # Compare hip and shoulder heights
        left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        
        # Standing if hips are below shoulders
        hip_y = (left_hip.y + right_hip.y) / 2
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        
        return hip_y > shoulder_y
    
    def _has_raised_arm(self, landmarks) -> bool:
        """Check if either arm is raised (for signaling)"""
        left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        
        # Arm is raised if wrist is above shoulder
        left_raised = left_wrist.y < left_shoulder.y
        right_raised = right_wrist.y < right_shoulder.y
        
        return left_raised or right_raised
    
    def _check_referee_clothing(self, frame, landmarks) -> bool:
        """
        Check if person is wearing referee attire (usually black shirt/pants)
        Not wearing a gi
        """
        # Get torso region
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
        
        h, w = frame.shape[:2]
        
        # Define torso region
        x1 = int(min(left_shoulder.x, right_shoulder.x) * w)
        x2 = int(max(left_shoulder.x, right_shoulder.x) * w)
        y1 = int(min(left_shoulder.y, right_shoulder.y) * h)
        y2 = int(max(left_hip.y, right_hip.y) * h)
        
        # Ensure valid coordinates
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return False
            
        # Extract torso region
        torso_region = frame[y1:y2, x1:x2]
        
        if torso_region.size == 0:
            return False
        
        # Check for black/dark clothing (referee uniform)
        hsv = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)
        
        # Black color range
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 50])
        
        mask = cv2.inRange(hsv, lower_black, upper_black)
        black_ratio = np.sum(mask > 0) / mask.size
        
        # Referees typically wear dark clothing
        return black_ratio > 0.3


class IBJJFGestureAnalyzer:
    """Analyze referee gestures from IBJJF videos"""
    
    IBJJF_GESTURES = {
        '2_points': {
            'fingers': 2,
            'description': 'Takedown, Sweep, Knee on belly',
            'arm_position': 'raised',
            'duration': 2.0
        },
        '3_points': {
            'fingers': 3,
            'description': 'Guard pass, Back control',
            'arm_position': 'raised',
            'duration': 2.0
        },
        '4_points': {
            'fingers': 4,
            'description': 'Mount, Back mount',
            'arm_position': 'raised',
            'duration': 2.0
        },
        'advantage': {
            'fingers': 0,
            'description': 'Advantage - closed fist',
            'arm_position': 'raised',
            'duration': 1.0
        },
        'penalty': {
            'fingers': 0,
            'description': 'Penalty - fist with other gesture',
            'arm_position': 'raised',
            'duration': 1.0
        },
        'start': {
            'fingers': -1,
            'description': 'Start match - both hands down',
            'arm_position': 'down_motion',
            'duration': 1.0
        },
        'stop': {
            'fingers': -1,
            'description': 'Stop match - hands crossed',
            'arm_position': 'crossed',
            'duration': 1.0
        }
    }
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.training_data = defaultdict(list)
        self.referee_isolator = MainRefereeIsolator()
        
    def analyze_video_for_gestures(self, video_path: str, output_dir: Path):
        """Analyze a video for referee gestures"""
        print(f"📹 Analyzing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = 0
        gesture_sequences = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Sample every 10th frame to speed up processing
            if frame_count % 10 != 0:
                continue
                
            # Find main referee
            referee_info = self.referee_isolator.find_main_referee(frame)
            
            if referee_info and referee_info['arm_raised']:
                # Extract referee region
                bbox = referee_info['bbox']
                referee_region = frame[
                    bbox['y']:bbox['y']+bbox['height'],
                    bbox['x']:bbox['x']+bbox['width']
                ]
                
                # Analyze hand gesture
                gesture = self._analyze_hand_gesture(referee_region)
                
                if gesture:
                    gesture['frame_number'] = frame_count
                    gesture['timestamp'] = frame_count / fps
                    gesture['referee_confidence'] = referee_info['confidence']
                    gesture_sequences.append(gesture)
                    
                    # Save training frame
                    self._save_training_frame(
                        referee_region, 
                        gesture, 
                        output_dir,
                        video_path,
                        frame_count
                    )
                    
            # Show progress
            if frame_count % 300 == 0:  # Every 10 seconds at 30fps
                print(f"  Processed {frame_count} frames, found {len(gesture_sequences)} gestures")
                
        cap.release()
        
        print(f"✅ Found {len(gesture_sequences)} referee gestures")
        return gesture_sequences
    
    def _analyze_hand_gesture(self, frame: np.ndarray) -> Optional[Dict]:
        """Analyze hand region for IBJJF gestures"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if not results.multi_hand_landmarks:
            return None
            
        # Count fingers for each hand
        finger_counts = []
        for hand_landmarks in results.multi_hand_landmarks:
            count = self._count_raised_fingers(hand_landmarks)
            finger_counts.append(count)
            
        if not finger_counts:
            return None
            
        # Use maximum finger count
        max_fingers = max(finger_counts)
        
        # Match to IBJJF gesture
        gesture_type = None
        if max_fingers == 0:
            gesture_type = 'advantage'
        elif max_fingers == 2:
            gesture_type = '2_points'
        elif max_fingers == 3:
            gesture_type = '3_points'
        elif max_fingers == 4:
            gesture_type = '4_points'
        else:
            return None  # Not a valid IBJJF gesture
            
        return {
            'type': gesture_type,
            'fingers': max_fingers,
            'confidence': 0.8,  # Placeholder
            'description': self.IBJJF_GESTURES[gesture_type]['description']
        }
    
    def _count_raised_fingers(self, hand_landmarks) -> int:
        """Count raised fingers in hand"""
        fingers_raised = 0
        
        # Thumb
        if hand_landmarks.landmark[4].y < hand_landmarks.landmark[3].y:
            fingers_raised += 1
            
        # Four fingers
        for finger_tip, finger_pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            if hand_landmarks.landmark[finger_tip].y < hand_landmarks.landmark[finger_pip].y:
                fingers_raised += 1
                
        return fingers_raised
    
    def _save_training_frame(self, frame, gesture, output_dir, video_url, frame_num):
        """Save frame for training"""
        gesture_dir = output_dir / gesture['type']
        gesture_dir.mkdir(parents=True, exist_ok=True)
        
        # Create unique filename
        video_id = video_url.split('=')[-1] if 'youtube' in video_url else 'local'
        filename = f"{video_id}_{frame_num:06d}.jpg"
        
        cv2.imwrite(str(gesture_dir / filename), frame)
        
        # Save metadata
        metadata = {
            'video_url': video_url,
            'frame_number': frame_num,
            'gesture': gesture,
            'saved_at': datetime.now().isoformat()
        }
        
        metadata_file = gesture_dir / f"{video_id}_{frame_num:06d}.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)


class IBJJFTrainingPipeline:
    """Complete pipeline for training on IBJJF videos"""
    
    def __init__(self):
        self.searcher = IBJJFYouTubeSearcher()
        self.analyzer = IBJJFGestureAnalyzer()
        self.output_dir = Path("training_data/ibjjf_auto")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def run_full_pipeline(self, max_videos=10):
        """Run the complete training pipeline"""
        print("="*60)
        print("IBJJF AUTOMATIC TRAINING PIPELINE")
        print("="*60)
        
        # Step 1: Search for videos
        print("\n📺 Step 1: Searching for IBJJF videos...")
        videos = self.searcher.search_ibjjf_videos(max_videos)
        
        # Step 2: Download and analyze each video
        print(f"\n📥 Step 2: Processing {len(videos)} videos...")
        
        all_gestures = []
        for i, video_url in enumerate(videos, 1):
            print(f"\n[{i}/{len(videos)}] Processing: {video_url}")
            
            # Download video
            video_path = self._download_video(video_url)
            
            if video_path and video_path.exists():
                # Analyze for gestures
                gestures = self.analyzer.analyze_video_for_gestures(
                    str(video_path),
                    self.output_dir
                )
                all_gestures.extend(gestures)
                
                # Clean up video file to save space (keep only frames)
                video_path.unlink()
        
        # Step 3: Generate training report
        print("\n📊 Step 3: Generating training report...")
        self._generate_training_report(all_gestures)
        
        print("\n✅ Training pipeline complete!")
        print(f"Total gestures collected: {len(all_gestures)}")
        
        # Show breakdown
        gesture_counts = defaultdict(int)
        for g in all_gestures:
            gesture_counts[g['type']] += 1
            
        print("\nGesture breakdown:")
        for gesture_type, count in gesture_counts.items():
            print(f"  {gesture_type}: {count} samples")
            
        return all_gestures
    
    def _download_video(self, video_url: str) -> Optional[Path]:
        """Download video from YouTube"""
        output_path = self.output_dir / "videos"
        output_path.mkdir(exist_ok=True)
        
        video_file = output_path / f"{video_url.split('=')[-1]}.mp4"
        
        # Skip if already downloaded
        if video_file.exists():
            print(f"  Video already downloaded: {video_file.name}")
            return video_file
        
        ydl_opts = {
            'format': 'best[height<=720]',
            'outtmpl': str(video_file),
            'quiet': True,
            'no_warnings': True
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                print(f"  Downloading video...")
                ydl.download([video_url])
                print(f"  ✅ Downloaded: {video_file.name}")
                return video_file
        except Exception as e:
            print(f"  ❌ Download failed: {e}")
            return None
    
    def _generate_training_report(self, gestures: List[Dict]):
        """Generate detailed training report"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_gestures': len(gestures),
            'videos_processed': len(self.searcher.found_videos),
            'gesture_breakdown': defaultdict(int),
            'confidence_stats': {
                'mean': 0,
                'min': 1.0,
                'max': 0.0
            },
            'video_sources': self.searcher.video_metadata
        }
        
        # Calculate statistics
        confidences = []
        for gesture in gestures:
            report['gesture_breakdown'][gesture['type']] += 1
            conf = gesture.get('confidence', 0)
            confidences.append(conf)
            report['confidence_stats']['min'] = min(report['confidence_stats']['min'], conf)
            report['confidence_stats']['max'] = max(report['confidence_stats']['max'], conf)
            
        if confidences:
            report['confidence_stats']['mean'] = np.mean(confidences)
            
        # Save report
        report_file = self.output_dir / "training_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
            
        print(f"📄 Report saved to: {report_file}")


def main():
    """Run the complete IBJJF training system"""
    pipeline = IBJJFTrainingPipeline()
    
    # Run with 5 videos for testing (increase for production)
    gestures = pipeline.run_full_pipeline(max_videos=5)
    
    print("\n🎯 Ready to train model with real IBJJF data!")
    print("Next steps:")
    print("1. Review collected frames in training_data/ibjjf_auto/")
    print("2. Train the model with the collected data")
    print("3. Test with live camera feed")

if __name__ == "__main__":
    main()