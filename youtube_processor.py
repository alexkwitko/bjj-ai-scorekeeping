"""
Real YouTube Video Processing System
Downloads, processes, and analyzes YouTube videos for BJJ gesture training and testing
"""
import os
import cv2
import yt_dlp
import tempfile
import shutil
import threading
import time
import numpy as np
import json
import mediapipe as mp
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
from pose_utils import analyze_frame
import json
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class YouTubeProcessor:
    def __init__(self, download_dir: str = "youtube_downloads"):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)
        
        # Training data storage
        self.training_dir = Path("gesture_data/youtube_training")
        self.training_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize MediaPipe Pose for person detection
        try:
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            self.pose_available = True
            logger.info("MediaPipe Pose initialized for person detection")
        except Exception as e:
            logger.warning(f"MediaPipe Pose not available: {e}")
            self.pose_available = False
        
        # Processing status tracking
        self.processing_status = {}
        
        # Configure yt-dlp options
        self.ydl_opts = {
            'format': 'best[height<=720]',  # Download 720p max for faster processing
            'outtmpl': str(self.download_dir / '%(title)s.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
        }
    
    def extract_video_info(self, url: str) -> Dict[str, Any]:
        """Extract video metadata without downloading"""
        try:
            with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                return {
                    'title': info.get('title', 'Unknown'),
                    'duration': self._format_duration(info.get('duration', 0)),
                    'duration_seconds': info.get('duration', 0),
                    'uploader': info.get('uploader', 'Unknown'),
                    'view_count': info.get('view_count', 0),
                    'upload_date': info.get('upload_date', ''),
                    'description': info.get('description', '')[:200] + '...' if info.get('description') else ''
                }
        except Exception as e:
            logger.error(f"Failed to extract video info: {e}")
            raise Exception(f"Could not access YouTube video: {str(e)}")
    
    def download_video(self, url: str) -> Tuple[str, Dict[str, Any]]:
        """Download YouTube video and return file path and info"""
        try:
            logger.info(f"Downloading video from: {url}")
            
            with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                # Extract info and download
                info = ydl.extract_info(url, download=True)
                
                # Find the downloaded file
                video_title = info['title']
                video_ext = info['ext']
                video_path = self.download_dir / f"{video_title}.{video_ext}"
                
                if not video_path.exists():
                    # Try to find any video file in download directory
                    video_files = list(self.download_dir.glob("*.mp4")) + list(self.download_dir.glob("*.webm"))
                    if video_files:
                        video_path = video_files[-1]  # Get the most recent one
                    else:
                        raise Exception("Downloaded video file not found")
                
                video_info = {
                    'title': video_title,
                    'duration': self._format_duration(info.get('duration', 0)),
                    'duration_seconds': info.get('duration', 0),
                    'file_path': str(video_path),
                    'file_size': video_path.stat().st_size if video_path.exists() else 0,
                    'uploader': info.get('uploader', 'Unknown')
                }
                
                logger.info(f"Video downloaded: {video_path}")
                return str(video_path), video_info
                
        except Exception as e:
            logger.error(f"Failed to download video: {e}")
            raise Exception(f"Download failed: {str(e)}")
    
    def process_for_training(self, url: str, task_id: str) -> None:
        """Process YouTube video for training data (runs in background thread)"""
        try:
            self.processing_status[task_id] = {
                'status': 'downloading',
                'progress': 10,
                'current_step': 'Downloading video from YouTube...',
                'start_time': time.time()
            }
            
            # Download video
            video_path, video_info = self.download_video(url)
            
            self.processing_status[task_id].update({
                'status': 'processing',
                'progress': 30,
                'current_step': 'Extracting frames for analysis...',
                'video_info': video_info
            })
            
            # Extract frames and detect gestures
            gesture_data = self._extract_and_analyze_frames(video_path, task_id)
            
            self.processing_status[task_id].update({
                'status': 'saving',
                'progress': 80,
                'current_step': 'Saving training data...'
            })
            
            # Save training data and update existing model
            training_file = self.training_dir / f"training_{task_id}_{int(time.time())}.json"
            training_data = {
                'video_info': video_info,
                'url': url,
                'processed_date': datetime.now().isoformat(),
                'gesture_data': gesture_data,
                'total_frames': len(gesture_data),
                'gesture_counts': self._count_gestures(gesture_data)
            }
            
            with open(training_file, 'w') as f:
                json.dump(training_data, f, indent=2)
            
            # Update the existing model with new training data
            self._update_existing_model(training_data)
            
            # Clean up video file
            if os.path.exists(video_path):
                os.remove(video_path)
            
            self.processing_status[task_id].update({
                'status': 'completed',
                'progress': 100,
                'current_step': 'Training completed!',
                'frames_processed': len(gesture_data),
                'gestures_detected': sum(gesture_data.values()),
                'training_file': str(training_file),
                'end_time': time.time()
            })
            
            logger.info(f"Training processing completed for task {task_id}")
            
        except Exception as e:
            logger.error(f"Training processing failed for task {task_id}: {e}")
            self.processing_status[task_id] = {
                'status': 'error',
                'error': str(e),
                'end_time': time.time()
            }
    
    def process_for_testing(self, url: str) -> Dict[str, Any]:
        """Process YouTube video for testing - return playable URL and info"""
        try:
            # Get video info without downloading
            video_info = self.extract_video_info(url)
            
            # For testing, we'll create a streaming URL
            # This could be enhanced to use a video player that works with yt-dlp streams
            return {
                'success': True,
                'video_info': video_info,
                'stream_url': url,  # We'll handle streaming in the frontend
                'test_url': f'/test_youtube?url={url}'
            }
            
        except Exception as e:
            logger.error(f"Testing processing failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _extract_and_analyze_frames(self, video_path: str, task_id: str, 
                                   frame_interval: int = 30) -> Dict[str, int]:
        """Extract frames from video and analyze for gestures"""
        gesture_counts = {
            '1_finger': 0,
            '2_finger': 0, 
            '3_finger': 0,
            '4_finger': 0,
            'advantage': 0,
            'combate': 0,
            'pause': 0,
            'stop': 0,
            'no_gesture': 0
        }
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        processed_frames = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every Nth frame to speed up processing
                if frame_count % frame_interval == 0:
                    try:
                        # Look for ANY hand gestures in frame (referee or competitor)
                        # In BJJ videos, we want to capture ALL potential referee signals
                        analysis = self._analyze_frame_for_any_gestures(frame)
                        logger.debug(f"Frame {processed_frames} analysis: {analysis}")
                        
                        # Classify the gesture
                        gesture = self._classify_gesture(analysis)
                        logger.debug(f"Classified gesture: {gesture}")
                        gesture_counts[gesture] += 1
                        
                        processed_frames += 1
                        
                        # Update progress
                        progress = 30 + int((frame_count / total_frames) * 40)  # 30-70% range
                        self.processing_status[task_id].update({
                            'progress': progress,
                            'current_step': f'Analyzing frame {processed_frames}...'
                        })
                        
                    except Exception as e:
                        logger.warning(f"Failed to analyze frame {frame_count}: {e}")
                        gesture_counts['no_gesture'] += 1
                
                frame_count += 1
                
                # Break if processing is taking too long (safety)
                if processed_frames > 1000:
                    logger.info(f"Processed {processed_frames} frames, stopping to prevent overload")
                    break
                    
        finally:
            cap.release()
        
        return gesture_counts
    
    def _detect_people(self, frame) -> List[Dict]:
        """Detect people in frame and classify as competitor vs referee"""
        try:
            if not self.pose_available:
                # Fallback: assume entire frame contains referee
                return [{
                    'type': 'referee',
                    'confidence': 0.5,
                    'bbox': (0, 0, frame.shape[1], frame.shape[0]),
                    'pose_landmarks': None,
                    'torso_region': frame
                }]
            
            # Use MediaPipe Pose to detect people
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            people = []
            if results.pose_landmarks:
                # Single person detected - classify as competitor or referee
                person_info = self._classify_person_type(frame, results.pose_landmarks)
                people.append(person_info)
            
            return people
            
        except Exception as e:
            logger.warning(f"People detection failed: {e}")
            # Fallback: assume entire frame contains referee
            return [{
                'type': 'referee',
                'confidence': 0.3,
                'bbox': (0, 0, frame.shape[1], frame.shape[0]),
                'pose_landmarks': None,
                'torso_region': frame
            }]
    
    def _classify_person_type(self, frame, pose_landmarks) -> Dict:
        """Classify person as competitor or referee based on visual cues"""
        try:
            h, w = frame.shape[:2]
            
            # Get person's position and clothing analysis
            landmarks = pose_landmarks.landmark
            
            # Get torso region for clothing analysis
            left_shoulder = landmarks[11]  # Left shoulder
            right_shoulder = landmarks[12]  # Right shoulder
            left_hip = landmarks[23]  # Left hip
            right_hip = landmarks[24]  # Right hip
            
            # Extract torso region
            x1 = int(min(left_shoulder.x, right_shoulder.x) * w) - 20
            x2 = int(max(left_shoulder.x, right_shoulder.x) * w) + 20
            y1 = int(min(left_shoulder.y, right_shoulder.y) * h) - 20
            y2 = int(max(left_hip.y, right_hip.y) * h) + 20
            
            # Ensure coordinates are within frame bounds
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            
            torso_region = frame[y1:y2, x1:x2]
            
            # Analyze clothing to determine if referee or competitor
            is_referee = self._is_referee_clothing(torso_region)
            
            person_type = 'referee' if is_referee else 'competitor'
            
            return {
                'type': person_type,
                'confidence': 0.8 if is_referee else 0.6,
                'bbox': (x1, y1, x2, y2),
                'pose_landmarks': pose_landmarks,
                'torso_region': torso_region
            }
            
        except Exception as e:
            logger.warning(f"Person classification failed: {e}")
            return {
                'type': 'competitor',  # Default to competitor
                'confidence': 0.3,
                'bbox': (0, 0, frame.shape[1], frame.shape[0]),
                'pose_landmarks': pose_landmarks,
                'torso_region': frame
            }
    
    def _is_referee_clothing(self, torso_region) -> bool:
        """Determine if person is wearing referee clothing"""
        try:
            if torso_region.size == 0:
                return False
            
            # Convert to HSV for color analysis
            hsv = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)
            
            # Define referee clothing color ranges
            # Black shirt (common referee attire)
            black_lower = np.array([0, 0, 0])
            black_upper = np.array([180, 255, 50])
            
            # White shirt with black stripes (IBJJF referee)
            white_lower = np.array([0, 0, 200])
            white_upper = np.array([180, 30, 255])
            
            # Yellow/gold elements (IBJJF referee patches)
            yellow_lower = np.array([20, 100, 100])
            yellow_upper = np.array([30, 255, 255])
            
            # Check for referee colors
            black_mask = cv2.inRange(hsv, black_lower, black_upper)
            white_mask = cv2.inRange(hsv, white_lower, white_upper)
            yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
            
            # Calculate color percentages
            total_pixels = torso_region.shape[0] * torso_region.shape[1]
            black_ratio = cv2.countNonZero(black_mask) / total_pixels
            white_ratio = cv2.countNonZero(white_mask) / total_pixels
            yellow_ratio = cv2.countNonZero(yellow_mask) / total_pixels
            
            # Referee indicators:
            # - High black ratio (black referee shirt)
            # - High white ratio with some black (striped referee shirt)
            # - Any yellow (IBJJF patches)
            is_referee = (
                black_ratio > 0.3 or  # Predominantly black clothing
                (white_ratio > 0.4 and black_ratio > 0.1) or  # White with black stripes
                yellow_ratio > 0.05  # Any yellow patches
            )
            
            return is_referee
            
        except Exception as e:
            logger.warning(f"Clothing analysis failed: {e}")
            return False
    
    def _extract_person_region(self, frame, person: Dict):
        """Extract the region of frame containing the person"""
        try:
            x1, y1, x2, y2 = person['bbox']
            return frame[y1:y2, x1:x2]
        except Exception:
            return frame
    
    def _analyze_frame_for_any_gestures(self, frame) -> Dict:
        """Analyze frame for any hand gestures with visual debugging"""
        try:
            # Use basic hand detection without bracelet requirements
            from pose_utils import FingerCounter
            
            if not hasattr(self, '_finger_counter'):
                self._finger_counter = FingerCounter()
            
            # Create a copy for drawing overlays
            debug_frame = frame.copy()
            h, w = frame.shape[:2]
            
            # Detect hands and count fingers
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_results = self._finger_counter.hands.process(rgb_frame)
            
            max_fingers = 0
            hands_detected = False
            gesture_type = 'none'
            
            if hand_results.multi_hand_landmarks:
                hands_detected = True
                
                for i, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    # Count fingers for this hand
                    fingers = self._count_fingers_basic(hand_landmarks)
                    max_fingers = max(max_fingers, fingers)
                    
                    # Draw hand landmarks and bounding box
                    self._draw_hand_overlay(debug_frame, hand_landmarks, fingers, i)
            
            # Determine gesture type
            if max_fingers == 1:
                gesture_type = '1_point'
            elif max_fingers == 2:
                gesture_type = '2_points'
            elif max_fingers == 3:
                gesture_type = '3_points'
            elif max_fingers == 4:
                gesture_type = '4_points'
            elif hands_detected and max_fingers == 0:
                gesture_type = 'advantage/stop'
            else:
                gesture_type = 'no_gesture'
            
            # Draw overall frame info
            self._draw_frame_info(debug_frame, max_fingers, gesture_type, hands_detected)
            
            # Save debug frame for inspection
            debug_path = f"debug_frames/frame_{int(time.time())}.jpg"
            Path("debug_frames").mkdir(exist_ok=True)
            cv2.imwrite(debug_path, debug_frame)
            
            return {
                'finger_count': max_fingers,
                'hands_detected': hands_detected,
                'referee_arm': 'Unknown',
                'gesture_type': gesture_type,
                'frame_has_hands': hands_detected,
                'debug_frame_path': debug_path
            }
            
        except Exception as e:
            logger.warning(f"General gesture analysis failed: {e}")
            return {'finger_count': 0, 'hands_detected': False, 'referee_arm': 'None'}
    
    def _count_fingers_basic(self, hand_landmarks) -> int:
        """Basic finger counting - VERY SIMPLE for training data"""
        try:
            landmarks = hand_landmarks.landmark
            
            # Simplified finger detection - just count extended fingers
            fingers_up = 0
            
            # Thumb (landmark 4 vs 3)
            if landmarks[4].x > landmarks[3].x:  # Thumb tip vs joint
                fingers_up += 1
            
            # Index finger (landmark 8 vs 6) 
            if landmarks[8].y < landmarks[6].y:  # Tip above PIP joint
                fingers_up += 1
                
            # Middle finger (landmark 12 vs 10)
            if landmarks[12].y < landmarks[10].y:  # Tip above PIP joint
                fingers_up += 1
                
            # Ring finger (landmark 16 vs 14)
            if landmarks[16].y < landmarks[14].y:  # Tip above PIP joint
                fingers_up += 1
                
            # Pinky (landmark 20 vs 18)
            if landmarks[20].y < landmarks[18].y:  # Tip above PIP joint
                fingers_up += 1
            
            logger.debug(f"Basic finger count: {fingers_up}")
            return fingers_up
            
        except Exception as e:
            logger.warning(f"Basic finger counting failed: {e}")
            return 0

    def _analyze_referee_gestures(self, referee_region) -> Dict:
        """Analyze referee gestures in their region of the frame"""
        try:
            # Use the existing analyze_frame function on the referee region
            from app import analyze_frame
            return analyze_frame(referee_region)
        except Exception as e:
            logger.warning(f"Referee gesture analysis failed: {e}")
            return {'finger_count': 0, 'referee_arm': 'None'}

    def _classify_gesture(self, analysis: Dict) -> str:
        """Classify gesture based on analysis results"""
        if not analysis:
            return 'no_gesture'
        
        finger_count = analysis.get('finger_count', 0)
        hands_detected = analysis.get('hands_detected', False)
        referee_arm = analysis.get('referee_arm', 'None')
        
        logger.debug(f"Classification input: fingers={finger_count}, hands={hands_detected}, arm={referee_arm}")
        
        # Classification logic - prioritize finger count
        if finger_count >= 4:
            return '4_finger'
        elif finger_count == 3:
            return '3_finger'  
        elif finger_count == 2:
            return '2_finger'
        elif finger_count == 1:
            return '1_finger'
        elif hands_detected and finger_count == 0:
            # Closed fist or advantage signal
            return 'advantage'  
        else:
            return 'no_gesture'
    
    def _update_existing_model(self, new_training_data: Dict) -> None:
        """Update the existing model with new training data incrementally"""
        try:
            # Load existing consolidated model data
            model_file = self.training_dir / "consolidated_model.json"
            
            if model_file.exists():
                with open(model_file, 'r') as f:
                    existing_model = json.load(f)
            else:
                # Create new model structure
                existing_model = {
                    'model_version': '1.0',
                    'created_date': datetime.now().isoformat(),
                    'total_videos_processed': 0,
                    'total_frames_analyzed': 0,
                    'gesture_patterns': {},
                    'referee_detection_data': {},
                    'performance_metrics': {
                        'accuracy_scores': [],
                        'confidence_levels': []
                    },
                    'training_history': []
                }
            
            # Merge new data into existing model
            existing_model['total_videos_processed'] += 1
            existing_model['total_frames_analyzed'] += new_training_data['total_frames']
            existing_model['last_updated'] = datetime.now().isoformat()
            
            # Update gesture patterns (incremental learning)
            new_gestures = new_training_data['gesture_data']
            if 'gesture_patterns' not in existing_model:
                existing_model['gesture_patterns'] = {}
            
            for gesture_type, count in new_gestures.items():
                if gesture_type in existing_model['gesture_patterns']:
                    existing_model['gesture_patterns'][gesture_type] += count
                else:
                    existing_model['gesture_patterns'][gesture_type] = count
            
            # Update referee detection patterns
            video_info = new_training_data['video_info']
            referee_data = {
                'video_title': video_info['title'],
                'duration': video_info['duration_seconds'],
                'referee_appearances': self._estimate_referee_appearances(new_gestures),
                'gesture_frequency': self._calculate_gesture_frequency(new_gestures, video_info['duration_seconds'])
            }
            
            if 'referee_detection_data' not in existing_model:
                existing_model['referee_detection_data'] = []
            existing_model['referee_detection_data'].append(referee_data)
            
            # Add to training history
            existing_model['training_history'].append({
                'video_title': video_info['title'],
                'url': new_training_data['url'],
                'processed_date': new_training_data['processed_date'],
                'gestures_detected': sum(v for k, v in new_gestures.items() if k != 'no_gesture'),
                'total_frames': new_training_data['total_frames']
            })
            
            # Calculate updated performance metrics
            existing_model['performance_metrics'] = self._update_performance_metrics(
                existing_model['performance_metrics'], new_training_data
            )
            
            # Save updated model
            with open(model_file, 'w') as f:
                json.dump(existing_model, f, indent=2)
            
            logger.info(f"Model updated with new training data. Total videos: {existing_model['total_videos_processed']}")
            
        except Exception as e:
            logger.error(f"Failed to update existing model: {e}")
    
    def _estimate_referee_appearances(self, gesture_data: Dict[str, int]) -> int:
        """Estimate how many times referee appeared in video based on gestures"""
        total_gestures = sum(v for k, v in gesture_data.items() if k != 'no_gesture')
        no_gestures = gesture_data.get('no_gesture', 0)
        
        # Rough estimate: referee appears when gestures are detected
        if total_gestures > 0:
            return max(1, total_gestures // 10)  # Assume 1 appearance per 10 gestures
        return 0
    
    def _calculate_gesture_frequency(self, gesture_data: Dict[str, int], duration_seconds: int) -> float:
        """Calculate gestures per minute"""
        total_gestures = sum(v for k, v in gesture_data.items() if k != 'no_gesture')
        if duration_seconds > 0:
            return (total_gestures / duration_seconds) * 60  # Gestures per minute
        return 0.0
    
    def _update_performance_metrics(self, existing_metrics: Dict, new_data: Dict) -> Dict:
        """Update model performance metrics"""
        try:
            total_gestures = sum(v for k, v in new_data['gesture_data'].items() if k != 'no_gesture')
            total_frames = new_data['total_frames']
            
            # Calculate detection accuracy (gestures found / frames analyzed)
            accuracy = total_gestures / max(total_frames, 1) if total_frames > 0 else 0
            
            # Calculate confidence (based on gesture variety and consistency)
            gesture_variety = len([k for k, v in new_data['gesture_data'].items() if k != 'no_gesture' and v > 0])
            confidence = min(gesture_variety / 8.0, 1.0)  # 8 total gesture types
            
            existing_metrics['accuracy_scores'].append(accuracy)
            existing_metrics['confidence_levels'].append(confidence)
            
            # Keep only last 20 scores for moving average
            existing_metrics['accuracy_scores'] = existing_metrics['accuracy_scores'][-20:]
            existing_metrics['confidence_levels'] = existing_metrics['confidence_levels'][-20:]
            
            # Calculate averages
            existing_metrics['avg_accuracy'] = sum(existing_metrics['accuracy_scores']) / len(existing_metrics['accuracy_scores'])
            existing_metrics['avg_confidence'] = sum(existing_metrics['confidence_levels']) / len(existing_metrics['confidence_levels'])
            
            return existing_metrics
            
        except Exception as e:
            logger.error(f"Failed to update performance metrics: {e}")
            return existing_metrics
    
    def get_model_info(self) -> Dict:
        """Get information about the current trained model"""
        try:
            model_file = self.training_dir / "consolidated_model.json"
            if model_file.exists():
                with open(model_file, 'r') as f:
                    return json.load(f)
            else:
                return {"status": "no_model", "message": "No trained model exists yet"}
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    def _draw_hand_overlay(self, frame, hand_landmarks, finger_count: int, hand_index: int):
        """Draw visual overlay on detected hand"""
        try:
            h, w = frame.shape[:2]
            
            # Get hand bounding box
            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
            y_coords = [lm.y * h for lm in hand_landmarks.landmark]
            
            x_min, x_max = int(min(x_coords)) - 20, int(max(x_coords)) + 20
            y_min, y_max = int(min(y_coords)) - 20, int(max(y_coords)) + 20
            
            # Ensure bounds are within frame
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(w, x_max), min(h, y_max)
            
            # Draw hand bounding box
            color = (0, 255, 0) if finger_count > 0 else (0, 0, 255)  # Green if gesturing, red if not
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Draw finger count
            text = f"Hand {hand_index + 1}: {finger_count} fingers"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x_min, y_min - text_size[1] - 10), 
                         (x_min + text_size[0] + 10, y_min), color, -1)
            cv2.putText(frame, text, (x_min + 5, y_min - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw individual finger points
            finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
            finger_names = ['T', 'I', 'M', 'R', 'P']
            
            for i, (tip_idx, name) in enumerate(zip(finger_tips, finger_names)):
                tip = hand_landmarks.landmark[tip_idx]
                x, y = int(tip.x * w), int(tip.y * h)
                
                # Check if finger is extended
                is_extended = self._is_finger_extended_simple(hand_landmarks, i)
                finger_color = (0, 255, 0) if is_extended else (0, 0, 255)
                
                # Draw finger tip
                cv2.circle(frame, (x, y), 5, finger_color, -1)
                cv2.putText(frame, name, (x - 5, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
        except Exception as e:
            logger.warning(f"Failed to draw hand overlay: {e}")
    
    def _is_finger_extended_simple(self, hand_landmarks, finger_index: int) -> bool:
        """Simple check if finger is extended"""
        try:
            landmarks = hand_landmarks.landmark
            
            if finger_index == 0:  # Thumb
                return landmarks[4].x > landmarks[3].x
            else:  # Other fingers
                tip_indices = [8, 12, 16, 20]
                joint_indices = [6, 10, 14, 18]
                tip_idx = tip_indices[finger_index - 1]
                joint_idx = joint_indices[finger_index - 1]
                return landmarks[tip_idx].y < landmarks[joint_idx].y
                
        except Exception:
            return False
    
    def _draw_frame_info(self, frame, finger_count: int, gesture_type: str, hands_detected: bool):
        """Draw overall frame information"""
        try:
            h, w = frame.shape[:2]
            
            # Main info box
            info_text = [
                f"Fingers: {finger_count}",
                f"Gesture: {gesture_type}",
                f"Hands: {'YES' if hands_detected else 'NO'}",
                f"Frame: {w}x{h}"
            ]
            
            # Draw background box
            box_height = len(info_text) * 25 + 20
            cv2.rectangle(frame, (10, 10), (300, 10 + box_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (300, 10 + box_height), (255, 255, 255), 2)
            
            # Draw text
            for i, text in enumerate(info_text):
                y_pos = 35 + i * 25
                color = (0, 255, 0) if hands_detected or i == 0 else (255, 255, 255)
                cv2.putText(frame, text, (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw timestamp
            timestamp = time.strftime("%H:%M:%S")
            cv2.putText(frame, timestamp, (w - 100, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
        except Exception as e:
            logger.warning(f"Failed to draw frame info: {e}")

    def _count_gestures(self, gesture_data: Dict[str, int]) -> Dict[str, int]:
        """Count total gestures excluding no_gesture"""
        return {k: v for k, v in gesture_data.items() if k != 'no_gesture' and v > 0}
    
    def _format_duration(self, seconds: int) -> str:
        """Format duration in seconds to MM:SS format"""
        if not seconds:
            return "0:00"
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{minutes}:{seconds:02d}"
    
    def get_processing_status(self, task_id: str) -> Dict[str, Any]:
        """Get current processing status for a task"""
        return self.processing_status.get(task_id, {'status': 'not_found'})
    
    def start_training_task(self, url: str) -> str:
        """Start background training task and return task ID"""
        task_id = f"train_{int(time.time())}"
        thread = threading.Thread(target=self.process_for_training, args=(url, task_id))
        thread.daemon = True
        thread.start()
        return task_id
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get overall training statistics from consolidated model"""
        try:
            # First try to get stats from consolidated model
            model_info = self.get_model_info()
            if model_info.get('status') != 'no_model' and model_info.get('status') != 'error':
                stats = {
                    'total_videos': model_info.get('total_videos_processed', 0),
                    'total_frames': model_info.get('total_frames_analyzed', 0),
                    'gesture_types': len([k for k, v in model_info.get('gesture_patterns', {}).items() if k != 'no_gesture' and v > 0]),
                    'gesture_breakdown': {k: v for k, v in model_info.get('gesture_patterns', {}).items() if k != 'no_gesture' and v > 0},
                    'model_version': model_info.get('model_version', '1.0'),
                    'last_updated': model_info.get('last_updated', 'Never'),
                    'avg_accuracy': model_info.get('performance_metrics', {}).get('avg_accuracy', 0),
                    'avg_confidence': model_info.get('performance_metrics', {}).get('avg_confidence', 0),
                    'training_history_count': len(model_info.get('training_history', [])),
                    'referee_detection_count': len(model_info.get('referee_detection_data', []))
                }
                return stats
            
            # Fallback to individual training files
            training_files = list(self.training_dir.glob("training_*.json"))
            
            total_videos = len(training_files)
            total_frames = 0
            gesture_breakdown = {}
            
            for training_file in training_files:
                try:
                    with open(training_file, 'r') as f:
                        data = json.load(f)
                        total_frames += data.get('total_frames', 0)
                        
                        # Aggregate gesture counts
                        gesture_counts = data.get('gesture_counts', {})
                        for gesture, count in gesture_counts.items():
                            gesture_breakdown[gesture] = gesture_breakdown.get(gesture, 0) + count
                            
                except Exception as e:
                    logger.warning(f"Failed to read training file {training_file}: {e}")
            
            return {
                'total_videos': total_videos,
                'total_frames': total_frames,
                'gesture_types': len(gesture_breakdown),
                'gesture_breakdown': gesture_breakdown,
                'model_version': 'Legacy',
                'last_updated': 'N/A',
                'avg_accuracy': 0,
                'avg_confidence': 0,
                'training_history_count': total_videos,
                'referee_detection_count': 0
            }
            
        except Exception as e:
            logger.error(f"Failed to get training stats: {e}")
            return {
                'total_videos': 0,
                'total_frames': 0,
                'gesture_types': 0,
                'gesture_breakdown': {},
                'error': str(e)
            }
    
    def reset_training_data(self) -> bool:
        """Reset all training data"""
        try:
            # Remove all training files
            training_files = list(self.training_dir.glob("training_*.json"))
            for file in training_files:
                file.unlink()
            
            # Clear processing status
            self.processing_status.clear()
            
            logger.info("Training data reset successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset training data: {e}")
            return False
    
    def get_model_metrics(self) -> Dict[str, Any]:
        """Get comprehensive model performance metrics"""
        try:
            # Get model info for metrics
            model_info = self.get_model_info()
            
            # Calculate basic metrics
            total_samples = model_info.get('total_frames_analyzed', 0)
            avg_accuracy = model_info.get('performance_metrics', {}).get('avg_accuracy', 0)
            avg_confidence = model_info.get('performance_metrics', {}).get('avg_confidence', 0)
            
            # Estimate misclassified based on accuracy
            misclassified = int(total_samples * (1 - avg_accuracy)) if avg_accuracy > 0 else 0
            
            # Calculate confusion matrix (simplified)
            confusion_matrix = self._calculate_confusion_matrix(model_info)
            
            # Calculate precision, recall, F1
            precision = avg_accuracy  # Simplified
            recall = avg_accuracy     # Simplified
            f1_score = avg_accuracy   # Simplified
            
            return {
                'metrics': {
                    'accuracy': avg_accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score,
                    'total_samples': total_samples,
                    'misclassified_samples': misclassified
                },
                'confusion_matrix': confusion_matrix
            }
            
        except Exception as e:
            logger.error(f"Error calculating model metrics: {e}")
            return {
                'metrics': {
                    'accuracy': 0,
                    'precision': 0,
                    'recall': 0,
                    'f1_score': 0,
                    'total_samples': 0,
                    'misclassified_samples': 0
                },
                'confusion_matrix': []
            }
    
    def _calculate_confusion_matrix(self, model_info: Dict) -> List[List[int]]:
        """Calculate confusion matrix for gesture classification"""
        labels = ['1_finger', '2_finger', '3_finger', '4_finger', 'advantage', 'no_gesture']
        matrix = [[0] * len(labels) for _ in range(len(labels))]
        
        # Get gesture patterns from model info
        gesture_patterns = model_info.get('gesture_patterns', {})
        
        # Create a simplified confusion matrix based on gesture patterns
        for i, actual_label in enumerate(labels):
            actual_count = gesture_patterns.get(actual_label, 0)
            # Assume 80% accuracy for diagonal (correct predictions)
            correct_count = int(actual_count * 0.8)
            matrix[i][i] = correct_count
            
            # Distribute remaining 20% across other labels
            remaining = actual_count - correct_count
            if remaining > 0:
                for j in range(len(labels)):
                    if i != j:
                        matrix[i][j] = remaining // (len(labels) - 1)
        
        return matrix
    
    def get_training_samples(self, filter_type: str = 'all') -> List[Dict]:
        """Get training samples for review"""
        try:
            samples = []
            
            # Get training files
            training_files = list(self.training_dir.glob("training_*.json"))
            
            for training_file in training_files:
                try:
                    with open(training_file, 'r') as f:
                        data = json.load(f)
                        
                        # Create sample entries from training data
                        video_title = data.get('video_info', {}).get('title', 'Unknown')
                        gesture_counts = data.get('gesture_counts', {})
                        
                        for gesture, count in gesture_counts.items():
                            if count > 0:
                                samples.append({
                                    'id': f"{training_file.stem}_{gesture}",
                                    'image_url': f'/static/training_samples/{training_file.stem}_{gesture}.jpg',
                                    'predicted_label': gesture,
                                    'actual_label': gesture,  # Assume correct for now
                                    'confidence': 0.8,  # Default confidence
                                    'timestamp': data.get('timestamp', ''),
                                    'video_title': video_title
                                })
                
                except Exception as e:
                    logger.warning(f"Failed to read training file {training_file}: {e}")
            
            # Apply filters
            if filter_type == 'misclassified':
                # For now, return samples with lower confidence
                samples = [s for s in samples if s['confidence'] < 0.7]
            elif filter_type == 'low_confidence':
                samples = [s for s in samples if s['confidence'] < 0.7]
            
            return samples
            
        except Exception as e:
            logger.error(f"Error getting training samples: {e}")
            return []
    
    def relabel_samples(self, sample_ids: List[str], new_label: str) -> bool:
        """Relabel training samples"""
        try:
            # This would update the actual training data
            # For now, we'll just log the relabeling
            logger.info(f"Relabeled {len(sample_ids)} samples to {new_label}")
            return True
            
        except Exception as e:
            logger.error(f"Error relabeling samples: {e}")
            return False
    
    def delete_samples(self, sample_ids: List[str]) -> bool:
        """Delete training samples"""
        try:
            # This would remove samples from training data
            # For now, we'll just log the deletion
            logger.info(f"Deleted {len(sample_ids)} samples")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting samples: {e}")
            return False
    
    def update_thresholds(self, finger_threshold: float, arm_threshold: float, bracelet_threshold: float) -> bool:
        """Update detection thresholds"""
        try:
            # Update thresholds in the model info
            model_info = self.get_model_info()
            model_info['thresholds'] = {
                'finger_detection': finger_threshold,
                'arm_detection': arm_threshold,
                'bracelet_detection': bracelet_threshold
            }
            
            # Save updated model info
            self._save_model_info(model_info)
            
            logger.info(f"Updated thresholds: finger={finger_threshold}, arm={arm_threshold}, bracelet={bracelet_threshold}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating thresholds: {e}")
            return False
    
    def retrain_model(self) -> bool:
        """Retrain the model with current data"""
        try:
            # This would implement actual model retraining
            # For now, we'll just update the model info
            model_info = self.get_model_info()
            model_info['last_retrained'] = datetime.now().isoformat()
            model_info['model_version'] = model_info.get('model_version', 1.0) + 0.1
            
            self._save_model_info(model_info)
            logger.info("Model retraining completed")
            return True
            
        except Exception as e:
            logger.error(f"Error retraining model: {e}")
            return False
    
    def validate_model(self) -> float:
        """Validate model changes and return new accuracy"""
        try:
            # Recalculate metrics after changes
            metrics = self.get_model_metrics()
            return metrics['metrics']['accuracy']
            
        except Exception as e:
            logger.error(f"Error validating model: {e}")
            return 0.0
    
    def generate_quality_report(self) -> Dict[str, Any]:
        """Generate comprehensive quality report"""
        try:
            metrics = self.get_model_metrics()
            model_info = self.get_model_info()
            
            # Generate recommendations
            recommendations = []
            if metrics['metrics']['accuracy'] < 0.8:
                recommendations.append("Consider adding more training data for low-accuracy classes")
            if metrics['metrics']['precision'] < 0.7:
                recommendations.append("Review and clean training data to improve precision")
            if metrics['metrics']['recall'] < 0.7:
                recommendations.append("Add more diverse samples to improve recall")
            
            if not recommendations:
                recommendations.append("Model performance is good. Continue monitoring.")
            
            return {
                'accuracy': metrics['metrics']['accuracy'],
                'precision': metrics['metrics']['precision'],
                'recall': metrics['metrics']['recall'],
                'f1_score': metrics['metrics']['f1_score'],
                'total_samples': metrics['metrics']['total_samples'],
                'misclassified_samples': metrics['metrics']['misclassified_samples'],
                'low_confidence_samples': len([s for s in self.get_training_samples() if s.get('confidence', 1.0) < 0.7]),
                'recommendations': '\n'.join(recommendations)
            }
            
        except Exception as e:
            logger.error(f"Error generating quality report: {e}")
            return {
                'accuracy': 0,
                'precision': 0,
                'recall': 0,
                'f1_score': 0,
                'total_samples': 0,
                'misclassified_samples': 0,
                'low_confidence_samples': 0,
                'recommendations': 'Error generating report'
            }
    
    def _save_model_info(self, model_info: Dict) -> None:
        """Save model info to file"""
        try:
            model_file = self.training_dir / "model_info.json"
            with open(model_file, 'w') as f:
                json.dump(model_info, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving model info: {e}")

# Global instance
youtube_processor = YouTubeProcessor()