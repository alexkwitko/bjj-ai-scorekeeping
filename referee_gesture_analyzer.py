#!/usr/bin/env python3
"""
Referee Gesture Analysis System
Analyzes YouTube IBJJF videos to identify and classify referee gestures for match control
"""

import cv2
import numpy as np
import mediapipe as mp
import yt_dlp
import json
import os
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
import math
import time
from datetime import datetime
import logging

class RefereeGestureAnalyzer:
    """Analyzes referee gestures from IBJJF competition videos"""
    
    def __init__(self, output_dir="referee_gestures"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/samples", exist_ok=True)
        os.makedirs(f"{output_dir}/data", exist_ok=True)
        
        # MediaPipe setup
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Gesture database
        self.gesture_database = {
            'combat_start': {
                'keywords': ['combate', 'fight', 'start', 'begin', 'allez'],
                'typical_gestures': [],
                'samples': []
            },
            'combat_stop': {
                'keywords': ['stop', 'pare', 'halt', 'break', 'separate'],
                'typical_gestures': [],
                'samples': []
            },
            'belt_adjustment': {
                'keywords': ['belt', 'gi', 'adjust', 'fix', 'uniform'],
                'typical_gestures': [],
                'samples': []
            },
            'timer_pause': {
                'keywords': ['time', 'pause', 'timeout', 'medical'],
                'typical_gestures': [],
                'samples': []
            },
            'timer_restart': {
                'keywords': ['restart', 'continue', 'time in', 'resume'],
                'typical_gestures': [],
                'samples': []
            },
            'submission_stop': {
                'keywords': ['tap', 'submission', 'finish', 'over'],
                'typical_gestures': [],
                'samples': []
            },
            'score_signal': {
                'keywords': ['points', 'score', 'advantage'],
                'typical_gestures': [],
                'samples': []
            },
            'penalty_signal': {
                'keywords': ['penalty', 'warning', 'fault'],
                'typical_gestures': [],
                'samples': []
            },
            'match_end': {
                'keywords': ['end', 'finish', 'time', 'winner'],
                'typical_gestures': [],
                'samples': []
            }
        }
        
        # Gesture recognition patterns
        self.gesture_patterns = {}
        
        # IBJJF video sources for analysis
        self.ibjjf_video_sources = [
            # World Championships
            "IBJJF World Championship 2023 highlights",
            "IBJJF Worlds 2022 black belt finals",
            "IBJJF World Championship referee signals",
            
            # Pan Championships  
            "IBJJF Pan Championship 2023 matches",
            "Pan Jiu Jitsu Championship referee",
            
            # Europeans
            "IBJJF European Championship 2023",
            "European Jiu Jitsu Championship referee",
            
            # Specific referee instruction videos
            "IBJJF referee seminar gestures",
            "BJJ referee signals explained",
            "IBJJF official referee training",
            "Brazilian Jiu Jitsu referee hand signals",
            
            # High-level competition footage
            "ADCC referee signals",
            "Jiu Jitsu referee gestures tutorial",
            "BJJ competition referee commands"
        ]
    
    def analyze_ibjjf_videos(self, max_videos=10):
        """Download and analyze IBJJF videos for referee gestures"""
        print("🎥 Starting IBJJF referee gesture analysis...")
        
        gesture_data = defaultdict(list)
        
        for search_term in self.ibjjf_video_sources[:max_videos]:
            print(f"\n📺 Searching for: {search_term}")
            
            try:
                # Search and download videos
                video_info = self._search_and_download_video(search_term)
                if not video_info:
                    continue
                
                video_path = video_info['video_path']
                print(f"✅ Downloaded: {video_path}")
                
                # Analyze video for referee gestures
                gestures = self._analyze_video_for_gestures(video_path, search_term)
                
                # Store gesture data
                for gesture_type, data in gestures.items():
                    gesture_data[gesture_type].extend(data)
                
                # Clean up video file to save space
                if os.path.exists(video_path):
                    os.remove(video_path)
                    
            except Exception as e:
                print(f"❌ Error processing {search_term}: {e}")
                continue
        
        # Process and save gesture patterns
        self._process_gesture_data(gesture_data)
        self._save_gesture_database()
        
        print(f"\n🎯 Analysis complete! Found patterns for {len(gesture_data)} gesture types")
        return gesture_data
    
    def _search_and_download_video(self, search_term: str) -> Optional[Dict]:
        """Search and download a specific video"""
        try:
            # yt-dlp options for video download
            ydl_opts = {
                'format': 'best[height<=720]',  # Limit to 720p for faster processing
                'outtmpl': f'{self.output_dir}/temp_%(title)s.%(ext)s',
                'quiet': True,
                'no_warnings': True,
                'extractaudio': False,
                'max_downloads': 1,
                'playlist_items': '1',  # Only first result
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Search for videos
                search_results = ydl.extract_info(
                    f"ytsearch1:{search_term}",
                    download=True
                )
                
                if not search_results or 'entries' not in search_results:
                    return None
                
                entry = search_results['entries'][0]
                video_path = ydl.prepare_filename(entry)
                
                # Handle different extensions
                if not os.path.exists(video_path):
                    base_path = os.path.splitext(video_path)[0]
                    for ext in ['.mp4', '.webm', '.mkv', '.avi']:
                        test_path = base_path + ext
                        if os.path.exists(test_path):
                            video_path = test_path
                            break
                
                if not os.path.exists(video_path):
                    return None
                
                return {
                    'video_path': video_path,
                    'title': entry.get('title', 'Unknown'),
                    'duration': entry.get('duration', 0),
                    'url': entry.get('webpage_url', ''),
                    'search_term': search_term
                }
                
        except Exception as e:
            print(f"❌ Error downloading video for '{search_term}': {e}")
            return None
    
    def _analyze_video_for_gestures(self, video_path: str, search_term: str) -> Dict:
        """Analyze video for referee gestures"""
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                print(f"❌ Cannot open video: {video_path}")
                return {}
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            print(f"📊 Analyzing video: {total_frames} frames at {fps:.1f} FPS")
            
            gesture_samples = defaultdict(list)
            frame_count = 0
            
            # Process every 30th frame for efficiency
            frame_skip = max(1, int(fps // 2))  # 2 times per second
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames for efficiency
                if frame_count % frame_skip != 0:
                    continue
                
                # Analyze frame for referee
                referee_data = self._detect_referee_in_frame(frame, frame_count / fps)
                
                if referee_data['referee_detected']:
                    # Classify potential gestures
                    gesture_classification = self._classify_referee_gesture(
                        referee_data, search_term, frame_count / fps
                    )
                    
                    if gesture_classification['gesture_type'] != 'unknown':
                        gesture_type = gesture_classification['gesture_type']
                        
                        # Save gesture sample
                        sample_data = {
                            'timestamp': frame_count / fps,
                            'confidence': gesture_classification['confidence'],
                            'pose_data': referee_data['pose_landmarks'],
                            'hand_data': referee_data['hand_landmarks'],
                            'gesture_description': gesture_classification['description'],
                            'search_context': search_term,
                            'frame_number': frame_count
                        }
                        
                        gesture_samples[gesture_type].append(sample_data)
                        
                        # Save frame sample for visual reference
                        self._save_gesture_frame_sample(
                            frame, gesture_type, len(gesture_samples[gesture_type])
                        )
                
                # Progress indicator
                if frame_count % (frame_skip * 100) == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% - Found {sum(len(samples) for samples in gesture_samples.values())} gesture samples")
            
            cap.release()
            
            print(f"✅ Analysis complete: {sum(len(samples) for samples in gesture_samples.values())} gestures found")
            return dict(gesture_samples)
            
        except Exception as e:
            print(f"❌ Error analyzing video: {e}")
            return {}
    
    def _detect_referee_in_frame(self, frame: np.ndarray, timestamp: float) -> Dict:
        """Detect referee in frame using pose and context"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Get pose and hand results
            pose_results = self.pose.process(rgb_frame)
            hand_results = self.hands.process(rgb_frame)
            
            referee_data = {
                'referee_detected': False,
                'confidence': 0.0,
                'pose_landmarks': None,
                'hand_landmarks': None,
                'referee_indicators': []
            }
            
            if pose_results.pose_landmarks:
                # Check if this person looks like a referee
                is_referee = self._identify_referee_by_context(pose_results, frame)
                
                if is_referee['is_referee']:
                    referee_data.update({
                        'referee_detected': True,
                        'confidence': is_referee['confidence'],
                        'pose_landmarks': self._extract_pose_landmarks(pose_results),
                        'hand_landmarks': self._extract_hand_landmarks(hand_results),
                        'referee_indicators': is_referee['indicators']
                    })
            
            return referee_data
            
        except Exception as e:
            return {
                'referee_detected': False,
                'confidence': 0.0,
                'pose_landmarks': None,
                'hand_landmarks': None,
                'referee_indicators': [],
                'error': str(e)
            }
    
    def _identify_referee_by_context(self, pose_results, frame: np.ndarray) -> Dict:
        """Identify if detected person is likely the referee"""
        try:
            indicators = []
            confidence = 0.0
            
            landmarks = pose_results.pose_landmarks.landmark
            
            # 1. Check position (referee usually stands)
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE]
            
            # Standing position indicator
            avg_hip_y = (left_hip.y + right_hip.y) / 2
            avg_knee_y = (left_knee.y + right_knee.y) / 2
            
            if avg_knee_y > avg_hip_y:  # Knees below hips = standing
                indicators.append('standing_position')
                confidence += 0.3
            
            # 2. Check for uniform color (refs often wear different colors)
            ref_uniform_indicator = self._check_referee_uniform(frame, landmarks)
            if ref_uniform_indicator:
                indicators.append('referee_uniform')
                confidence += 0.2
            
            # 3. Check for authoritative gestures (arms extended, pointing)
            gesture_authority = self._check_authority_gestures(landmarks)
            if gesture_authority:
                indicators.append('authority_gesture')
                confidence += 0.3
            
            # 4. Check central position in frame
            center_x = (landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER].x + 
                       landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].x) / 2
            
            if 0.3 < center_x < 0.7:  # Central in frame
                indicators.append('central_position')
                confidence += 0.2
            
            return {
                'is_referee': confidence > 0.5,
                'confidence': min(confidence, 1.0),
                'indicators': indicators
            }
            
        except Exception as e:
            return {
                'is_referee': False,
                'confidence': 0.0,
                'indicators': [],
                'error': str(e)
            }
    
    def _check_referee_uniform(self, frame: np.ndarray, landmarks) -> bool:
        """Check for referee uniform characteristics"""
        try:
            # Get torso region
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP]
            
            h, w = frame.shape[:2]
            
            # Define torso bounding box
            x1 = int(min(left_shoulder.x, left_hip.x) * w) - 20
            y1 = int(min(left_shoulder.y, right_shoulder.y) * h) - 10
            x2 = int(max(right_shoulder.x, right_hip.x) * w) + 20
            y2 = int(max(left_hip.y, right_hip.y) * h) + 10
            
            # Ensure bounds are valid
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return False
            
            torso_region = frame[y1:y2, x1:x2]
            
            # Check for dark colors (referees often wear black/dark blue)
            avg_color = np.mean(torso_region, axis=(0, 1))
            is_dark = np.mean(avg_color) < 100  # Dark clothing
            
            return is_dark
            
        except Exception as e:
            return False
    
    def _check_authority_gestures(self, landmarks) -> bool:
        """Check for authoritative referee gestures"""
        try:
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            
            # Check if arms are extended (typical referee gesture)
            left_arm_extended = left_wrist.x < left_shoulder.x - 0.1  # Left arm out
            right_arm_extended = right_wrist.x > right_shoulder.x + 0.1  # Right arm out
            
            # Check if hands are raised (stop gesture, point, etc.)
            left_hand_raised = left_wrist.y < left_shoulder.y - 0.1
            right_hand_raised = right_wrist.y < right_shoulder.y - 0.1
            
            return (left_arm_extended or right_arm_extended or 
                   left_hand_raised or right_hand_raised)
            
        except Exception as e:
            return False
    
    def _classify_referee_gesture(self, referee_data: Dict, search_context: str, timestamp: float) -> Dict:
        """Classify the referee gesture based on pose and context"""
        try:
            if not referee_data['referee_detected']:
                return {'gesture_type': 'unknown', 'confidence': 0.0, 'description': 'No referee detected'}
            
            pose_landmarks = referee_data['pose_landmarks']
            hand_landmarks = referee_data['hand_landmarks']
            
            # Get key body points
            left_wrist = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
            right_wrist = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            left_shoulder = pose_landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = pose_landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            nose = pose_landmarks[self.mp_pose.PoseLandmark.NOSE.value]
            
            gesture_type = 'unknown'
            confidence = 0.0
            description = ''
            
            # 1. COMBAT START - Both arms extended forward/apart, pointing gesture
            if (left_wrist['x'] < left_shoulder['x'] - 0.15 and 
                right_wrist['x'] > right_shoulder['x'] + 0.15 and
                abs(left_wrist['y'] - right_wrist['y']) < 0.1):
                
                gesture_type = 'combat_start'
                confidence = 0.8
                description = 'Both arms extended horizontally - Combat start signal'
            
            # 2. COMBAT STOP - Both hands raised up, palms forward
            elif (left_wrist['y'] < left_shoulder['y'] - 0.2 and 
                  right_wrist['y'] < right_shoulder['y'] - 0.2 and
                  abs(left_wrist['x'] - left_shoulder['x']) < 0.1 and
                  abs(right_wrist['x'] - right_shoulder['x']) < 0.1):
                
                gesture_type = 'combat_stop'
                confidence = 0.9
                description = 'Both hands raised up - Stop signal'
            
            # 3. BELT ADJUSTMENT - Pointing down or circular motion
            elif (min(left_wrist['y'], right_wrist['y']) > max(left_shoulder['y'], right_shoulder['y']) + 0.1):
                if 'belt' in search_context.lower() or 'gi' in search_context.lower():
                    gesture_type = 'belt_adjustment'
                    confidence = 0.7
                    description = 'Pointing downward - Belt/Gi adjustment signal'
            
            # 4. TIMER PAUSE - One hand up in stop gesture
            elif ((left_wrist['y'] < left_shoulder['y'] - 0.2 and right_wrist['y'] > right_shoulder['y']) or
                  (right_wrist['y'] < right_shoulder['y'] - 0.2 and left_wrist['y'] > left_shoulder['y'])):
                
                if 'time' in search_context.lower() or 'pause' in search_context.lower():
                    gesture_type = 'timer_pause'
                    confidence = 0.75
                    description = 'One hand raised - Timer pause signal'
            
            # 5. TIMER RESTART - Circular motion or forward wave
            elif (abs(left_wrist['x'] - right_wrist['x']) > 0.3 and
                  abs(left_wrist['y'] - right_wrist['y']) < 0.15):
                
                if 'restart' in search_context.lower() or 'continue' in search_context.lower():
                    gesture_type = 'timer_restart'
                    confidence = 0.7
                    description = 'Arms apart horizontally - Timer restart signal'
            
            # 6. SUBMISSION STOP - Quick downward motion or separation gesture
            elif (left_wrist['y'] > left_shoulder['y'] + 0.1 and 
                  right_wrist['y'] > right_shoulder['y'] + 0.1):
                
                if 'submission' in search_context.lower() or 'tap' in search_context.lower():
                    gesture_type = 'submission_stop'
                    confidence = 0.8
                    description = 'Hands moving down/apart - Submission stop signal'
            
            # 7. SCORE SIGNAL - Pointing or counting gestures
            elif ((left_wrist['x'] < left_shoulder['x'] - 0.2 and left_wrist['y'] < left_shoulder['y']) or
                  (right_wrist['x'] > right_shoulder['x'] + 0.2 and right_wrist['y'] < right_shoulder['y'])):
                
                if 'score' in search_context.lower() or 'points' in search_context.lower():
                    gesture_type = 'score_signal'
                    confidence = 0.6
                    description = 'Pointing gesture - Score signal'
            
            # 8. MATCH END - Arms crossed or raised
            elif (abs(left_wrist['x'] - right_wrist['x']) < 0.1 and
                  left_wrist['y'] < left_shoulder['y'] - 0.1 and
                  right_wrist['y'] < right_shoulder['y'] - 0.1):
                
                if 'end' in search_context.lower() or 'finish' in search_context.lower():
                    gesture_type = 'match_end'
                    confidence = 0.7
                    description = 'Arms raised/crossed - Match end signal'
            
            # Enhance confidence based on search context
            for keyword in self.gesture_database.get(gesture_type, {}).get('keywords', []):
                if keyword.lower() in search_context.lower():
                    confidence = min(confidence + 0.1, 1.0)
                    break
            
            return {
                'gesture_type': gesture_type,
                'confidence': confidence,
                'description': description,
                'timestamp': timestamp,
                'context_match': any(kw in search_context.lower() 
                                   for kw in self.gesture_database.get(gesture_type, {}).get('keywords', []))
            }
            
        except Exception as e:
            return {
                'gesture_type': 'unknown',
                'confidence': 0.0,
                'description': f'Classification error: {str(e)}',
                'timestamp': timestamp
            }
    
    def _extract_pose_landmarks(self, pose_results) -> Dict:
        """Extract pose landmarks as dictionary"""
        if not pose_results.pose_landmarks:
            return {}
        
        landmarks = {}
        for idx, landmark in enumerate(pose_results.pose_landmarks.landmark):
            landmarks[idx] = {
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
                'visibility': landmark.visibility
            }
        return landmarks
    
    def _extract_hand_landmarks(self, hand_results) -> List[Dict]:
        """Extract hand landmarks as list of dictionaries"""
        if not hand_results.multi_hand_landmarks:
            return []
        
        hands_data = []
        for hand_landmarks in hand_results.multi_hand_landmarks:
            hand_data = {}
            for idx, landmark in enumerate(hand_landmarks.landmark):
                hand_data[idx] = {
                    'x': landmark.x,
                    'y': landmark.y,
                    'z': landmark.z
                }
            hands_data.append(hand_data)
        return hands_data
    
    def _save_gesture_frame_sample(self, frame: np.ndarray, gesture_type: str, sample_num: int):
        """Save frame sample for visual reference"""
        try:
            sample_dir = f"{self.output_dir}/samples/{gesture_type}"
            os.makedirs(sample_dir, exist_ok=True)
            
            filename = f"{sample_dir}/sample_{sample_num:04d}.jpg"
            cv2.imwrite(filename, frame)
            
        except Exception as e:
            print(f"Error saving gesture sample: {e}")
    
    def _process_gesture_data(self, gesture_data: Dict):
        """Process collected gesture data to identify patterns"""
        try:
            print("\n🧠 Processing gesture patterns...")
            
            for gesture_type, samples in gesture_data.items():
                if not samples:
                    continue
                
                print(f"Processing {gesture_type}: {len(samples)} samples")
                
                # Analyze pose patterns
                pose_patterns = self._analyze_pose_patterns(samples)
                
                # Store in gesture database
                self.gesture_database[gesture_type]['typical_gestures'] = pose_patterns
                self.gesture_database[gesture_type]['samples'] = len(samples)
                
                # Create gesture pattern for recognition
                self.gesture_patterns[gesture_type] = self._create_gesture_pattern(samples)
            
            print("✅ Gesture pattern processing complete")
            
        except Exception as e:
            print(f"❌ Error processing gesture data: {e}")
    
    def _analyze_pose_patterns(self, samples: List[Dict]) -> Dict:
        """Analyze pose patterns from samples"""
        try:
            if not samples:
                return {}
            
            # Collect key pose points
            left_wrist_positions = []
            right_wrist_positions = []
            left_shoulder_positions = []
            right_shoulder_positions = []
            
            for sample in samples:
                pose_data = sample.get('pose_data', {})
                if not pose_data:
                    continue
                
                # Extract key points
                lw = pose_data.get(self.mp_pose.PoseLandmark.LEFT_WRIST.value, {})
                rw = pose_data.get(self.mp_pose.PoseLandmark.RIGHT_WRIST.value, {})
                ls = pose_data.get(self.mp_pose.PoseLandmark.LEFT_SHOULDER.value, {})
                rs = pose_data.get(self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value, {})
                
                if all(pos for pos in [lw, rw, ls, rs]):
                    left_wrist_positions.append([lw['x'], lw['y']])
                    right_wrist_positions.append([rw['x'], rw['y']])
                    left_shoulder_positions.append([ls['x'], ls['y']])
                    right_shoulder_positions.append([rs['x'], rs['y']])
            
            if not left_wrist_positions:
                return {}
            
            # Calculate average positions and variations
            patterns = {
                'left_wrist_avg': np.mean(left_wrist_positions, axis=0).tolist(),
                'right_wrist_avg': np.mean(right_wrist_positions, axis=0).tolist(),
                'left_shoulder_avg': np.mean(left_shoulder_positions, axis=0).tolist(),
                'right_shoulder_avg': np.mean(right_shoulder_positions, axis=0).tolist(),
                'left_wrist_std': np.std(left_wrist_positions, axis=0).tolist(),
                'right_wrist_std': np.std(right_wrist_positions, axis=0).tolist(),
                'sample_count': len(samples),
                'confidence_avg': np.mean([s.get('confidence', 0) for s in samples])
            }
            
            return patterns
            
        except Exception as e:
            print(f"Error analyzing pose patterns: {e}")
            return {}
    
    def _create_gesture_pattern(self, samples: List[Dict]) -> Dict:
        """Create recognition pattern from samples"""
        try:
            pattern = {
                'sample_count': len(samples),
                'recognition_criteria': {},
                'confidence_threshold': 0.6
            }
            
            # Extract common features
            pose_data = [s.get('pose_data', {}) for s in samples if s.get('pose_data')]
            
            if pose_data:
                # Calculate gesture characteristics
                pattern['recognition_criteria'] = {
                    'arm_position': self._calculate_arm_position_criteria(pose_data),
                    'hand_height': self._calculate_hand_height_criteria(pose_data),
                    'gesture_symmetry': self._calculate_symmetry_criteria(pose_data)
                }
            
            return pattern
            
        except Exception as e:
            return {'error': str(e)}
    
    def _calculate_arm_position_criteria(self, pose_data: List[Dict]) -> Dict:
        """Calculate arm position criteria"""
        try:
            criteria = {
                'left_arm_extended': 0,
                'right_arm_extended': 0,
                'both_arms_up': 0,
                'both_arms_down': 0
            }
            
            for pose in pose_data:
                lw = pose.get(self.mp_pose.PoseLandmark.LEFT_WRIST.value, {})
                rw = pose.get(self.mp_pose.PoseLandmark.RIGHT_WRIST.value, {})
                ls = pose.get(self.mp_pose.PoseLandmark.LEFT_SHOULDER.value, {})
                rs = pose.get(self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value, {})
                
                if all(p for p in [lw, rw, ls, rs]):
                    if lw['x'] < ls['x'] - 0.1:
                        criteria['left_arm_extended'] += 1
                    if rw['x'] > rs['x'] + 0.1:
                        criteria['right_arm_extended'] += 1
                    if lw['y'] < ls['y'] - 0.1 and rw['y'] < rs['y'] - 0.1:
                        criteria['both_arms_up'] += 1
                    if lw['y'] > ls['y'] + 0.1 and rw['y'] > rs['y'] + 0.1:
                        criteria['both_arms_down'] += 1
            
            # Convert to percentages
            total = len(pose_data)
            for key in criteria:
                criteria[key] = criteria[key] / total if total > 0 else 0
            
            return criteria
            
        except Exception as e:
            return {}
    
    def _calculate_hand_height_criteria(self, pose_data: List[Dict]) -> Dict:
        """Calculate hand height criteria"""
        try:
            heights = {'left_wrist': [], 'right_wrist': []}
            
            for pose in pose_data:
                lw = pose.get(self.mp_pose.PoseLandmark.LEFT_WRIST.value, {})
                rw = pose.get(self.mp_pose.PoseLandmark.RIGHT_WRIST.value, {})
                
                if lw:
                    heights['left_wrist'].append(lw['y'])
                if rw:
                    heights['right_wrist'].append(rw['y'])
            
            criteria = {}
            for hand, height_list in heights.items():
                if height_list:
                    criteria[f'{hand}_avg_height'] = np.mean(height_list)
                    criteria[f'{hand}_height_std'] = np.std(height_list)
            
            return criteria
            
        except Exception as e:
            return {}
    
    def _calculate_symmetry_criteria(self, pose_data: List[Dict]) -> Dict:
        """Calculate gesture symmetry criteria"""
        try:
            symmetry_scores = []
            
            for pose in pose_data:
                lw = pose.get(self.mp_pose.PoseLandmark.LEFT_WRIST.value, {})
                rw = pose.get(self.mp_pose.PoseLandmark.RIGHT_WRIST.value, {})
                
                if lw and rw:
                    # Calculate symmetry score
                    height_diff = abs(lw['y'] - rw['y'])
                    symmetry_score = 1.0 - min(height_diff, 1.0)
                    symmetry_scores.append(symmetry_score)
            
            if symmetry_scores:
                return {
                    'avg_symmetry': np.mean(symmetry_scores),
                    'symmetry_consistency': 1.0 - np.std(symmetry_scores)
                }
            
            return {}
            
        except Exception as e:
            return {}
    
    def _save_gesture_database(self):
        """Save gesture database to file"""
        try:
            database_path = f"{self.output_dir}/data/gesture_database.json"
            
            # Convert numpy arrays to lists for JSON serialization
            serializable_db = {}
            for gesture_type, data in self.gesture_database.items():
                serializable_db[gesture_type] = {}
                for key, value in data.items():
                    if isinstance(value, np.ndarray):
                        serializable_db[gesture_type][key] = value.tolist()
                    else:
                        serializable_db[gesture_type][key] = value
            
            with open(database_path, 'w') as f:
                json.dump(serializable_db, f, indent=2)
            
            # Save gesture patterns separately
            patterns_path = f"{self.output_dir}/data/gesture_patterns.json"
            with open(patterns_path, 'w') as f:
                json.dump(self.gesture_patterns, f, indent=2, default=str)
            
            print(f"✅ Gesture database saved to {database_path}")
            print(f"✅ Gesture patterns saved to {patterns_path}")
            
        except Exception as e:
            print(f"❌ Error saving gesture database: {e}")
    
    def get_gesture_summary(self) -> Dict:
        """Get summary of analyzed gestures"""
        summary = {
            'total_gesture_types': len(self.gesture_database),
            'analyzed_gestures': {},
            'most_reliable_gestures': [],
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        for gesture_type, data in self.gesture_database.items():
            sample_count = data.get('samples', 0)
            if sample_count > 0:
                summary['analyzed_gestures'][gesture_type] = {
                    'samples': sample_count,
                    'confidence': data.get('typical_gestures', {}).get('confidence_avg', 0)
                }
        
        # Sort by reliability (sample count * confidence)
        reliable_gestures = []
        for gesture_type, info in summary['analyzed_gestures'].items():
            reliability = info['samples'] * info['confidence']
            reliable_gestures.append((gesture_type, reliability, info))
        
        reliable_gestures.sort(key=lambda x: x[1], reverse=True)
        summary['most_reliable_gestures'] = reliable_gestures[:5]
        
        return summary


def main():
    """Test referee gesture analyzer"""
    analyzer = RefereeGestureAnalyzer()
    
    print("🤖 BJJ Referee Gesture Analyzer")
    print("This will analyze IBJJF videos to learn referee gestures for:")
    print("- Combat start/stop")
    print("- Timer pause/restart") 
    print("- Belt adjustment")
    print("- Submission detection")
    print("- Score signals")
    print("- Match end")
    
    try:
        # Analyze videos
        gesture_data = analyzer.analyze_ibjjf_videos(max_videos=5)
        
        # Get summary
        summary = analyzer.get_gesture_summary()
        
        print(f"\n📊 ANALYSIS COMPLETE")
        print(f"Total gesture types analyzed: {summary['total_gesture_types']}")
        print(f"Gestures with samples: {len(summary['analyzed_gestures'])}")
        
        print(f"\n🎯 Most reliable gestures:")
        for gesture_type, reliability, info in summary['most_reliable_gestures']:
            print(f"  {gesture_type}: {info['samples']} samples, {info['confidence']:.2f} confidence")
        
        print(f"\n💾 Data saved to: {analyzer.output_dir}/")
        
    except KeyboardInterrupt:
        print("\n⏹️ Analysis interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")

if __name__ == "__main__":
    main()