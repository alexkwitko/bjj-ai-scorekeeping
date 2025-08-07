#!/usr/bin/env python3
"""
Continuous Video Stream Handler with Complete BJJ Detection System
Handles camera, upload, and YouTube video sources with continuous MediaPipe processing
"""

import cv2
import threading
import queue
import time
import base64
import numpy as np
from pose_utils import finger_counter
import mediapipe as mp

class BJJVideoStreamHandler:
    """Complete BJJ video stream processor with all detection features"""
    
    def __init__(self):
        self.cap = None
        self.is_running = False
        self.frame_queue = queue.Queue(maxsize=5)  # Limit queue size
        self.current_frame = None
        self.detection_stats = {
            'total_frames': 0,
            'hands_detected': 0,
            'referee_detected': 0,
            'fighters_detected': 0
        }
        
        # MediaPipe setup for continuous processing
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        
        # Initialize hands detector optimized for continuous video
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,     # CONTINUOUS VIDEO MODE
            max_num_hands=6,             # Referee + 2 fighters = max 6 hands
            min_detection_confidence=0.01,
            min_tracking_confidence=0.01,
            model_complexity=1
        )
        
        # Initialize pose detector for referee/fighter detection  
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.1
        )
        
        self.thread = None
        self.current_detection_result = None
        
    def start_camera_stream(self):
        """Start continuous camera stream"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise Exception("Cannot open camera")
            
            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.is_running = True
            self.thread = threading.Thread(target=self._process_stream, daemon=True)
            self.thread.start()
            
            print("✅ Camera stream started")
            return True
            
        except Exception as e:
            print(f"❌ Camera stream failed: {e}")
            return False
    
    def start_video_file_stream(self, video_path):
        """Start continuous video file stream"""
        try:
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                raise Exception(f"Cannot open video file: {video_path}")
            
            self.is_running = True
            self.thread = threading.Thread(target=self._process_stream, daemon=True)
            self.thread.start()
            
            print(f"✅ Video file stream started: {video_path}")
            return True
            
        except Exception as e:
            print(f"❌ Video file stream failed: {e}")
            return False
    
    def start_youtube_stream(self, youtube_url):
        """Start continuous YouTube stream"""
        try:
            import yt_dlp
            
            ydl_opts = {
                'format': 'best[height<=720]',
                'quiet': True
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=False)
                video_url = info['url']
            
            self.cap = cv2.VideoCapture(video_url)
            if not self.cap.isOpened():
                raise Exception("Cannot open YouTube stream")
            
            self.is_running = True
            self.thread = threading.Thread(target=self._process_stream, daemon=True)
            self.thread.start()
            
            print(f"✅ YouTube stream started: {youtube_url}")
            return True
            
        except Exception as e:
            print(f"❌ YouTube stream failed: {e}")
            return False
    
    def _process_stream(self):
        """Main processing loop for continuous stream"""
        print("🔄 Starting continuous video processing...")
        
        while self.is_running and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                if hasattr(self.cap, 'get') and self.cap.get(cv2.CAP_PROP_POS_FRAMES) == self.cap.get(cv2.CAP_PROP_FRAME_COUNT):
                    # End of video file, loop it
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("⚠️ Failed to read frame, stopping stream")
                    break
            
            # Process frame with all detection layers
            processed_frame = self._process_frame_complete(frame)
            
            # Update current frame
            self.current_frame = processed_frame
            
            # Add to queue for web interface (non-blocking)
            try:
                self.frame_queue.put_nowait(processed_frame)
            except queue.Full:
                # Remove oldest frame if queue is full
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(processed_frame)
                except queue.Empty:
                    pass
            
            time.sleep(0.033)  # ~30 FPS
        
        print("🛑 Video processing stopped")
    
    def _process_frame_complete(self, frame):
        """Complete frame processing with all BJJ detection features"""
        if frame is None:
            return None
        
        self.detection_stats['total_frames'] += 1
        
        # Create a copy for drawing
        display_frame = frame.copy()
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process hands
        hands_results = self.hands.process(rgb_frame)
        
        # Process pose for referee/fighter detection
        pose_results = self.pose.process(rgb_frame)
        
        # Build comprehensive detection result
        detection_result = {
            'hands_detected': False,
            'num_hands': 0,
            'referee_hand': None,
            'referee_scoring_hand': None,
            'fighter_a_hands': [],
            'fighter_b_hands': [],
            'bracelet_info': {'detected': False, 'color': None, 'hand': None, 'on_right': False},
            'watch_info': {'detected': False, 'color': None, 'hand': None, 'on_left': False},
            'referee_detected': False,
            'fighters_detected': {'count': 0, 'gi_colors': []},
            'second_belt_detected': False,
            'ibjjf_compliance': {'bracelet_right': False, 'watch_left': False}
        }
        
        # 1. HAND DETECTION AND LANDMARKS
        if hands_results.multi_hand_landmarks:
            self.detection_stats['hands_detected'] += 1
            detection_result['hands_detected'] = True
            detection_result['num_hands'] = len(hands_results.multi_hand_landmarks)
            
            # Draw hand landmarks like debug script
            for hand_landmarks in hands_results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    display_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
            
            # Status text like debug script
            cv2.putText(display_frame, f"✅ HANDS: {detection_result['num_hands']}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 2. ARM SIDE DETECTION (LEFT/RIGHT HAND)
            detection_result = self._detect_arm_sides(hands_results, detection_result, display_frame)
            
            # 3. BRACELET DETECTION WITH COLOR
            detection_result = self._detect_bracelet(frame, hands_results, detection_result, display_frame)
            
            # 4. WATCH DETECTION WITH COLOR
            detection_result = self._detect_watch(frame, hands_results, detection_result, display_frame)
            
            # 5. REFEREE SCORING HAND DETECTION
            detection_result = self._detect_referee_scoring_hand(hands_results, detection_result, display_frame)
            
        else:
            cv2.putText(display_frame, "❌ NO HANDS", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # 6. REFEREE DETECTION
        if pose_results.pose_landmarks:
            detection_result = self._detect_referee(pose_results, detection_result, display_frame)
        
        # 7. FIGHTER SIDE DETECTION
        detection_result = self._detect_fighter_sides(frame, detection_result, display_frame)
        
        # 8. GI COLOR DETECTION
        detection_result = self._detect_gi_colors(frame, detection_result, display_frame)
        
        # 9. SECOND BELT DETECTION
        detection_result = self._detect_second_belt(frame, detection_result, display_frame)
        
        # 10. IBJJF COMPLIANCE CHECK
        detection_result = self._check_ibjjf_compliance(detection_result, display_frame)
        
        # 11. SCORE ASSIGNMENT
        detection_result = self._assign_scores(detection_result, display_frame)
        
        # 12. DETECTION STATISTICS (like debug script)
        self._draw_detection_stats(display_frame)
        
        # Store current detection result
        self.current_detection_result = detection_result
        
        return display_frame
    
    def _detect_arm_sides(self, hands_results, detection_result, display_frame):
        """Detect left/right arm for each hand"""
        if not hands_results.multi_handedness:
            return detection_result
        
        arms_detected = {'left': [], 'right': []}
        
        for idx, (hand_landmarks, handedness) in enumerate(zip(hands_results.multi_hand_landmarks, hands_results.multi_handedness)):
            # Get hand classification (Left/Right)
            hand_label = handedness.classification[0].label  # 'Left' or 'Right'
            confidence = handedness.classification[0].score
            
            # Convert coordinates to pixel space
            h, w = display_frame.shape[:2]
            wrist = hand_landmarks.landmark[0]  # Wrist landmark
            wrist_x, wrist_y = int(wrist.x * w), int(wrist.y * h)
            
            # Store arm information
            arm_info = {
                'hand_index': idx,
                'confidence': confidence,
                'wrist_position': (wrist_x, wrist_y),
                'landmarks': hand_landmarks
            }
            
            if hand_label == 'Left':
                arms_detected['left'].append(arm_info)
                # Draw left hand indicator
                cv2.putText(display_frame, f"LEFT HAND", 
                           (wrist_x - 50, wrist_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                arms_detected['right'].append(arm_info)
                # Draw right hand indicator
                cv2.putText(display_frame, f"RIGHT HAND", 
                           (wrist_x - 50, wrist_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Update detection result
        detection_result['arm_sides'] = arms_detected
        detection_result['left_hands_count'] = len(arms_detected['left'])
        detection_result['right_hands_count'] = len(arms_detected['right'])
        
        # Draw arm side summary
        cv2.putText(display_frame, f"L:{len(arms_detected['left'])} R:{len(arms_detected['right'])}", 
                   (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return detection_result
    
    def _detect_bracelet(self, frame, hands_results, detection_result, display_frame):
        """Detect bracelet with color and thickness"""
        if not hands_results.multi_hand_landmarks or 'arm_sides' not in detection_result:
            return detection_result
        
        bracelet_info = {
            'detected': False,
            'color': None,
            'hand': None,
            'on_right': False,
            'thickness': 0,
            'confidence': 0.0
        }
        
        # Check each detected hand for bracelet
        for side, hands in detection_result['arm_sides'].items():
            for hand_info in hands:
                hand_landmarks = hand_info['landmarks']
                wrist_pos = hand_info['wrist_position']
                
                # Define wrist region for bracelet detection
                h, w = frame.shape[:2]
                wrist_x, wrist_y = wrist_pos
                
                # Create region around wrist (larger area for bracelets)
                region_size = 80  # Larger for thick bracelets
                x1 = max(0, wrist_x - region_size)
                x2 = min(w, wrist_x + region_size)
                y1 = max(0, wrist_y - region_size//2)
                y2 = min(h, wrist_y + region_size//2)
                
                wrist_region = frame[y1:y2, x1:x2]
                
                if wrist_region.size == 0:
                    continue
                
                # Detect bracelet using color and thickness analysis
                bracelet_detected, color, thickness = self._analyze_bracelet_region(wrist_region)
                
                if bracelet_detected:
                    bracelet_info['detected'] = True
                    bracelet_info['color'] = color
                    bracelet_info['hand'] = side
                    bracelet_info['on_right'] = (side == 'right')
                    bracelet_info['thickness'] = thickness
                    bracelet_info['confidence'] = 0.8
                    
                    # Draw bracelet detection
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(display_frame, f"BRACELET ({color})", 
                               (wrist_x - 60, wrist_y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    break  # Found bracelet, stop searching
        
        detection_result['bracelet_info'] = bracelet_info
        return detection_result
    
    def _analyze_bracelet_region(self, region):
        """Analyze wrist region for bracelet presence and characteristics"""
        if region.size == 0:
            return False, None, 0
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Color ranges for common bracelet colors
        color_ranges = {
            'blue': [(100, 50, 50), (130, 255, 255)],
            'red': [(0, 50, 50), (10, 255, 255)],  # Lower red
            'red2': [(170, 50, 50), (180, 255, 255)],  # Upper red
            'green': [(40, 50, 50), (80, 255, 255)],
            'yellow': [(20, 50, 50), (40, 255, 255)],
            'black': [(0, 0, 0), (180, 255, 50)],
            'white': [(0, 0, 200), (180, 30, 255)]
        }
        
        best_color = None
        max_coverage = 0
        thickness = 0
        
        for color_name, (lower, upper) in color_ranges.items():
            if color_name == 'red2':  # Handle red wrap-around
                mask1 = cv2.inRange(hsv, np.array(color_ranges['red'][0]), np.array(color_ranges['red'][1]))
                mask2 = cv2.inRange(hsv, np.array(lower), np.array(upper))
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            
            # Calculate coverage percentage
            coverage = np.sum(mask > 0) / mask.size
            
            # Calculate thickness (height of detected area)
            if coverage > 0.1:  # Minimum coverage threshold
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    # Find largest contour and calculate its thickness
                    largest_contour = max(contours, key=cv2.contourArea)
                    _, _, _, h = cv2.boundingRect(largest_contour)
                    current_thickness = h
                    
                    # Bracelets should be thicker than watches (>15 pixels)
                    if coverage > max_coverage and current_thickness > 15:
                        max_coverage = coverage
                        best_color = color_name
                        thickness = current_thickness
        
        # Determine if bracelet detected (high coverage + sufficient thickness)
        detected = max_coverage > 0.15 and thickness > 15
        
        return detected, best_color, thickness
    
    def _detect_watch(self, frame, hands_results, detection_result, display_frame):
        """Detect watch with color (thinner than bracelet)"""
        if not hands_results.multi_hand_landmarks or 'arm_sides' not in detection_result:
            return detection_result
        
        watch_info = {
            'detected': False,
            'color': None,
            'hand': None,
            'on_left': False,
            'thickness': 0,
            'confidence': 0.0
        }
        
        # Check each detected hand for watch
        for side, hands in detection_result['arm_sides'].items():
            for hand_info in hands:
                hand_landmarks = hand_info['landmarks']
                wrist_pos = hand_info['wrist_position']
                
                # Define wrist region for watch detection
                h, w = frame.shape[:2]
                wrist_x, wrist_y = wrist_pos
                
                # Create region around wrist (smaller area for watches)
                region_size = 60  # Smaller for thin watches
                x1 = max(0, wrist_x - region_size)
                x2 = min(w, wrist_x + region_size)
                y1 = max(0, wrist_y - region_size//2)
                y2 = min(h, wrist_y + region_size//2)
                
                wrist_region = frame[y1:y2, x1:x2]
                
                if wrist_region.size == 0:
                    continue
                
                # Skip if bracelet already detected on this hand
                if (detection_result.get('bracelet_info', {}).get('detected') and 
                    detection_result['bracelet_info'].get('hand') == side):
                    continue
                
                # Detect watch using color and thickness analysis
                watch_detected, color, thickness = self._analyze_watch_region(wrist_region)
                
                if watch_detected:
                    watch_info['detected'] = True
                    watch_info['color'] = color
                    watch_info['hand'] = side
                    watch_info['on_left'] = (side == 'left')
                    watch_info['thickness'] = thickness
                    watch_info['confidence'] = 0.8
                    
                    # Draw watch detection
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(display_frame, f"WATCH ({color})", 
                               (wrist_x - 50, wrist_y - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
                    break  # Found watch, stop searching
        
        detection_result['watch_info'] = watch_info
        return detection_result
    
    def _analyze_watch_region(self, region):
        """Analyze wrist region for watch presence and characteristics"""
        if region.size == 0:
            return False, None, 0
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Color ranges for common watch colors (similar to bracelet but focused on watch materials)
        color_ranges = {
            'black': [(0, 0, 0), (180, 255, 50)],       # Common watch band color
            'brown': [(10, 50, 20), (20, 255, 200)],    # Leather bands
            'silver': [(0, 0, 180), (180, 30, 255)],    # Metal bands
            'gold': [(15, 50, 100), (25, 255, 255)],    # Gold bands
            'blue': [(100, 50, 50), (130, 255, 255)],   # Sport bands
            'white': [(0, 0, 200), (180, 30, 255)],     # White bands
            'red': [(0, 50, 50), (10, 255, 255)]        # Red sport bands
        }
        
        best_color = None
        max_coverage = 0
        thickness = 0
        
        for color_name, (lower, upper) in color_ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            
            # Calculate coverage percentage
            coverage = np.sum(mask > 0) / mask.size
            
            # Calculate thickness (height of detected area)
            if coverage > 0.08:  # Lower threshold for watches
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    # Find largest contour and calculate its thickness
                    largest_contour = max(contours, key=cv2.contourArea)
                    _, _, _, h = cv2.boundingRect(largest_contour)
                    current_thickness = h
                    
                    # Watches should be thinner than bracelets (5-15 pixels)
                    if coverage > max_coverage and 5 <= current_thickness <= 15:
                        max_coverage = coverage
                        best_color = color_name
                        thickness = current_thickness
        
        # Determine if watch detected (moderate coverage + appropriate thickness)
        detected = max_coverage > 0.1 and 5 <= thickness <= 15
        
        return detected, best_color, thickness
    
    def _detect_referee_scoring_hand(self, hands_results, detection_result, display_frame):
        """Detect which referee hand is making scoring gesture"""
        if not hands_results.multi_hand_landmarks or 'arm_sides' not in detection_result:
            return detection_result
        
        scoring_info = {
            'referee_hand': None,
            'gesture_type': 'none',
            'confidence': 0.0,
            'finger_count': 0
        }
        
        # Analyze each detected hand for scoring gestures
        for side, hands in detection_result['arm_sides'].items():
            for hand_info in hands:
                landmarks = hand_info['landmarks']
                
                # Count fingers using landmark positions
                finger_count = self._count_extended_fingers(landmarks)
                
                # Determine if this is a scoring gesture
                gesture_type = self._classify_ibjjf_gesture(finger_count)
                
                if gesture_type != 'none':
                    # Check if this hand has referee equipment (bracelet on right or watch on left)
                    is_referee_hand = self._is_referee_hand(side, detection_result)
                    
                    if is_referee_hand:
                        scoring_info['referee_hand'] = side
                        scoring_info['gesture_type'] = gesture_type
                        scoring_info['finger_count'] = finger_count
                        scoring_info['confidence'] = 0.9
                        
                        # Draw scoring gesture indicator
                        wrist_x, wrist_y = hand_info['wrist_position']
                        cv2.putText(display_frame, f"SCORING: {gesture_type}", 
                                   (wrist_x - 70, wrist_y - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.circle(display_frame, (wrist_x, wrist_y), 30, (0, 255, 255), 3)
                        
                        break
        
        detection_result['referee_scoring_hand'] = scoring_info['referee_hand']
        detection_result['scoring_gesture'] = scoring_info
        return detection_result
    
    def _count_extended_fingers(self, landmarks):
        """Count extended fingers from hand landmarks"""
        # Finger tip and PIP landmarks
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        finger_pips = [3, 6, 10, 14, 18]
        
        extended_count = 0
        
        # Check each finger
        for i, (tip, pip) in enumerate(zip(finger_tips, finger_pips)):
            if i == 0:  # Thumb - check x-axis
                if landmarks.landmark[tip].x > landmarks.landmark[pip].x:  # Thumb extended
                    extended_count += 1
            else:  # Other fingers - check y-axis
                if landmarks.landmark[tip].y < landmarks.landmark[pip].y:  # Finger extended
                    extended_count += 1
        
        return extended_count
    
    def _classify_ibjjf_gesture(self, finger_count):
        """Classify IBJJF scoring gestures based on finger count"""
        if finger_count == 0:
            return 'advantage'  # Closed fist = advantage
        elif finger_count == 2:
            return '2_points'
        elif finger_count == 3:
            return '3_points'
        elif finger_count == 4:
            return '4_points'
        elif finger_count == 5:
            return 'stop'  # Open hand = stop/reset
        else:
            return 'none'  # Invalid gesture
    
    def _is_referee_hand(self, hand_side, detection_result):
        """Check if hand belongs to referee based on equipment"""
        bracelet_info = detection_result.get('bracelet_info', {})
        watch_info = detection_result.get('watch_info', {})
        
        # Referee should have bracelet on right hand OR watch on left hand
        if (bracelet_info.get('detected') and bracelet_info.get('hand') == hand_side and hand_side == 'right'):
            return True
        if (watch_info.get('detected') and watch_info.get('hand') == hand_side and hand_side == 'left'):
            return True
        
        return False
    
    def _detect_referee(self, pose_results, detection_result, display_frame):
        """Detect referee in the frame using pose landmarks"""
        if not pose_results.pose_landmarks:
            return detection_result
        
        referee_info = {
            'detected': False,
            'position': None,
            'confidence': 0.0,
            'body_landmarks': None
        }
        
        # Get pose landmarks
        landmarks = pose_results.pose_landmarks.landmark
        h, w = display_frame.shape[:2]
        
        # Check if person is in referee position (standing, centered)
        # Key landmarks: nose, shoulders, hips
        nose = landmarks[0]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        # Calculate center position
        center_x = (left_shoulder.x + right_shoulder.x) / 2 * w
        center_y = (left_shoulder.y + right_shoulder.y) / 2 * h
        
        # Check if person is upright (shoulders above hips)
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        hip_y = (left_hip.y + right_hip.y) / 2
        is_upright = shoulder_y < hip_y
        
        # Check if person is in center area of frame (referee position)
        is_centered = 0.3 * w < center_x < 0.7 * w
        
        if is_upright and is_centered:
            referee_info['detected'] = True
            referee_info['position'] = (int(center_x), int(center_y))
            referee_info['confidence'] = 0.8
            referee_info['body_landmarks'] = landmarks
            
            # Draw referee detection
            self.mp_drawing.draw_landmarks(display_frame, pose_results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            cv2.putText(display_frame, "REFEREE DETECTED", 
                       (int(center_x - 80), int(center_y - 100)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.circle(display_frame, (int(center_x), int(center_y)), 50, (255, 255, 0), 3)
            
            self.detection_stats['referee_detected'] += 1
        
        detection_result['referee_detected'] = referee_info['detected']
        detection_result['referee_info'] = referee_info
        return detection_result
    
    def _detect_fighter_sides(self, frame, detection_result, display_frame):
        """Detect Fighter A and Fighter B positions"""
        if 'arm_sides' not in detection_result:
            return detection_result
        
        h, w = frame.shape[:2]
        fighters = {'fighter_a': [], 'fighter_b': []}
        
        # Analyze hand positions to determine fighter sides
        all_hands = []
        for side, hands in detection_result['arm_sides'].items():
            for hand_info in hands:
                wrist_x, wrist_y = hand_info['wrist_position']
                # Skip referee hands
                if not self._is_referee_hand(side, detection_result):
                    all_hands.append({
                        'side': side,
                        'position': (wrist_x, wrist_y),
                        'x': wrist_x,
                        'info': hand_info
                    })
        
        # Sort hands by x-position (left to right)
        all_hands.sort(key=lambda h: h['x'])
        
        # Assign fighters based on position
        # Left side = Fighter A (typically blue), Right side = Fighter B (typically white)
        center_x = w / 2
        
        for hand in all_hands:
            wrist_x, wrist_y = hand['position']
            
            if wrist_x < center_x - 50:  # Left side with margin
                fighters['fighter_a'].append(hand)
                # Draw Fighter A indicator
                cv2.putText(display_frame, "FIGHTER A", 
                           (wrist_x - 50, wrist_y - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.circle(display_frame, (wrist_x, wrist_y), 40, (255, 0, 0), 2)
                
            elif wrist_x > center_x + 50:  # Right side with margin
                fighters['fighter_b'].append(hand)
                # Draw Fighter B indicator
                cv2.putText(display_frame, "FIGHTER B", 
                           (wrist_x - 50, wrist_y - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.circle(display_frame, (wrist_x, wrist_y), 40, (0, 0, 255), 2)
        
        # Update detection statistics
        fighter_count = len(fighters['fighter_a']) + len(fighters['fighter_b'])
        if fighter_count > 0:
            self.detection_stats['fighters_detected'] += 1
        
        detection_result['fighter_a_hands'] = fighters['fighter_a']
        detection_result['fighter_b_hands'] = fighters['fighter_b']
        detection_result['fighters_detected'] = {'count': fighter_count, 'gi_colors': []}
        
        return detection_result
    
    def _detect_gi_colors(self, frame, detection_result, display_frame):
        """Detect gi colors for each fighter"""
        if 'fighter_a_hands' not in detection_result:
            return detection_result
        
        gi_colors = []
        h, w = frame.shape[:2]
        
        # Analyze gi colors for each fighter
        for fighter_name in ['fighter_a_hands', 'fighter_b_hands']:
            fighter_hands = detection_result.get(fighter_name, [])
            
            if fighter_hands:
                # Sample gi color from area around fighter hands
                colors_sampled = []
                
                for hand in fighter_hands:
                    wrist_x, wrist_y = hand['position']
                    
                    # Define sampling region (chest/torso area relative to hand)
                    # Assume torso is below and towards center from hand position
                    sample_x = int(wrist_x * 0.8 + w * 0.2)  # Move towards center
                    sample_y = int(wrist_y + 100)  # Move down to torso area
                    
                    # Create sampling region
                    region_size = 80
                    x1 = max(0, sample_x - region_size)
                    x2 = min(w, sample_x + region_size)
                    y1 = max(0, sample_y - region_size)
                    y2 = min(h, sample_y + region_size)
                    
                    if x1 < x2 and y1 < y2:
                        gi_region = frame[y1:y2, x1:x2]
                        color = self._analyze_gi_color(gi_region)
                        if color:
                            colors_sampled.append(color)
                            
                            # Draw sampling region
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
                            cv2.putText(display_frame, f"GI: {color}", 
                                       (sample_x - 30, sample_y - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Determine most common color
                if colors_sampled:
                    gi_color = max(set(colors_sampled), key=colors_sampled.count)
                    gi_colors.append(gi_color)
                else:
                    gi_colors.append('unknown')
            else:
                gi_colors.append('unknown')
        
        # Update detection result
        if 'fighters_detected' in detection_result:
            detection_result['fighters_detected']['gi_colors'] = gi_colors
        
        return detection_result
    
    def _analyze_gi_color(self, region):
        """Analyze region to determine gi color"""
        if region.size == 0:
            return None
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Define gi color ranges
        color_ranges = {
            'white': [(0, 0, 200), (180, 30, 255)],      # White gi
            'blue': [(100, 50, 50), (130, 255, 255)],    # Blue gi
            'black': [(0, 0, 0), (180, 255, 50)],        # Black gi
            'navy': [(110, 50, 20), (130, 255, 100)],    # Navy gi
        }
        
        best_color = None
        max_coverage = 0
        
        for color_name, (lower, upper) in color_ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            coverage = np.sum(mask > 0) / mask.size
            
            if coverage > max_coverage and coverage > 0.3:  # Minimum coverage for gi detection
                max_coverage = coverage
                best_color = color_name
        
        return best_color
    
    def _detect_second_belt(self, frame, detection_result, display_frame):
        """Detect if fighter has second belt"""
        if 'fighter_a_hands' not in detection_result:
            return detection_result
        
        second_belt_detected = False
        
        # Check waist area for second belt around each fighter
        for fighter_name in ['fighter_a_hands', 'fighter_b_hands']:
            fighter_hands = detection_result.get(fighter_name, [])
            
            for hand in fighter_hands:
                wrist_x, wrist_y = hand['position']
                
                # Define waist region (below torso, around belt area)
                belt_x = wrist_x
                belt_y = wrist_y + 200  # Approximate waist level
                
                # Sample belt area
                h, w = frame.shape[:2]
                region_size = 60
                x1 = max(0, belt_x - region_size)
                x2 = min(w, belt_x + region_size)
                y1 = max(0, belt_y - 15)  # Narrow vertical range for belt
                y2 = min(h, belt_y + 15)
                
                if x1 < x2 and y1 < y2:
                    belt_region = frame[y1:y2, x1:x2]
                    has_second_belt = self._analyze_second_belt(belt_region)
                    
                    if has_second_belt:
                        second_belt_detected = True
                        # Draw second belt detection
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
                        cv2.putText(display_frame, "2ND BELT", 
                                   (belt_x - 40, belt_y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
                        break
        
        detection_result['second_belt_detected'] = second_belt_detected
        return detection_result
    
    def _analyze_second_belt(self, region):
        """Analyze region for second belt presence"""
        if region.size == 0:
            return False
        
        # Convert to HSV
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        
        # Look for distinct belt colors (different from gi)
        belt_color_ranges = {
            'black': [(0, 0, 0), (180, 255, 50)],
            'brown': [(10, 50, 20), (20, 255, 200)],
            'red': [(0, 50, 50), (10, 255, 255)],
            'coral': [(5, 100, 100), (15, 255, 255)]  # Coral belt
        }
        
        for color_name, (lower, upper) in belt_color_ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            coverage = np.sum(mask > 0) / mask.size
            
            # Check for horizontal belt pattern
            if coverage > 0.2:  # Significant coverage
                # Additional check: belt should be horizontal
                horizontal_lines = self._detect_horizontal_pattern(mask)
                if horizontal_lines > 0:
                    return True
        
        return False
    
    def _detect_horizontal_pattern(self, mask):
        """Detect horizontal patterns in mask (for belt detection)"""
        # Use horizontal morphology to detect belt-like patterns
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
        horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Count horizontal pattern pixels
        horizontal_pixels = np.sum(horizontal > 0)
        return horizontal_pixels
    
    def _check_ibjjf_compliance(self, detection_result, display_frame):
        """Check IBJJF rules: bracelet on right, watch on left"""
        bracelet_info = detection_result.get('bracelet_info', {})
        watch_info = detection_result.get('watch_info', {})
        
        # IBJJF Rules:
        # - Referee bracelet must be on RIGHT hand
        # - Referee watch must be on LEFT hand
        bracelet_compliant = bracelet_info.get('on_right', False) if bracelet_info.get('detected') else True
        watch_compliant = watch_info.get('on_left', False) if watch_info.get('detected') else True
        
        detection_result['ibjjf_compliance'] = {
            'bracelet_right': bracelet_compliant,
            'watch_left': watch_compliant,
            'overall_compliant': bracelet_compliant and watch_compliant
        }
        
        # Draw compliance status
        if detection_result['ibjjf_compliance']['overall_compliant']:
            compliance_text = "✅ IBJJF COMPLIANT"
            color = (0, 255, 0)  # Green
        else:
            compliance_text = "⚠️ IBJJF VIOLATION"
            color = (0, 165, 255)  # Orange
            
            # Show specific violations
            violations = []
            if bracelet_info.get('detected') and not bracelet_compliant:
                violations.append("Bracelet wrong hand")
            if watch_info.get('detected') and not watch_compliant:
                violations.append("Watch wrong hand")
            
            if violations:
                violation_text = " | ".join(violations)
                cv2.putText(display_frame, violation_text,
                           (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        cv2.putText(display_frame, compliance_text,
                   (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return detection_result
    
    def _assign_scores(self, detection_result, display_frame):
        """Track which fighter gets score based on referee hand"""
        scoring_gesture = detection_result.get('scoring_gesture', {})
        referee_hand = scoring_gesture.get('referee_hand')
        gesture_type = scoring_gesture.get('gesture_type', 'none')
        
        if referee_hand and gesture_type != 'none' and gesture_type != 'stop':
            # Determine which fighter gets the score based on referee hand direction
            fighter_a_hands = detection_result.get('fighter_a_hands', [])
            fighter_b_hands = detection_result.get('fighter_b_hands', [])
            
            score_assignment = {
                'scoring': True,
                'gesture': gesture_type,
                'points': self._gesture_to_points(gesture_type),
                'awarded_to': None,
                'referee_hand': referee_hand
            }
            
            # Logic for score assignment based on referee hand position and fighter positions
            if fighter_a_hands and fighter_b_hands:
                # Get average positions
                avg_fighter_a_x = sum(h['x'] for h in fighter_a_hands) / len(fighter_a_hands)
                avg_fighter_b_x = sum(h['x'] for h in fighter_b_hands) / len(fighter_b_hands)
                
                # Determine which fighter is closer to referee's scoring hand
                # This is a simplified logic - in reality, referee points towards fighter
                h, w = display_frame.shape[:2]
                center_x = w / 2
                
                if referee_hand == 'left':
                    # Left hand typically points to right side (Fighter B)
                    score_assignment['awarded_to'] = 'fighter_b'
                else:
                    # Right hand typically points to left side (Fighter A)
                    score_assignment['awarded_to'] = 'fighter_a'
                
                # Draw score assignment
                award_text = f"SCORE: {score_assignment['points']} pts to {score_assignment['awarded_to'].upper()}"
                cv2.putText(display_frame, award_text,
                           (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                # Draw arrow pointing to fighter
                if score_assignment['awarded_to'] == 'fighter_a' and fighter_a_hands:
                    target_x = int(avg_fighter_a_x)
                    cv2.arrowedLine(display_frame, (200, 240), (target_x, 200), (255, 255, 255), 3)
                elif score_assignment['awarded_to'] == 'fighter_b' and fighter_b_hands:
                    target_x = int(avg_fighter_b_x)
                    cv2.arrowedLine(display_frame, (w-200, 240), (target_x, 200), (255, 255, 255), 3)
            
            detection_result['score_assignment'] = score_assignment
        else:
            detection_result['score_assignment'] = {'scoring': False}
        
        return detection_result
    
    def _gesture_to_points(self, gesture_type):
        """Convert gesture type to IBJJF points"""
        point_map = {
            'advantage': 0,  # Advantage doesn't add points, just advantage
            '2_points': 2,
            '3_points': 3,
            '4_points': 4,
            'stop': 0
        }
        return point_map.get(gesture_type, 0)
    
    def _draw_detection_stats(self, display_frame):
        """Draw detection statistics like debug script"""
        total = self.detection_stats['total_frames']
        hands_detected = self.detection_stats['hands_detected']
        
        if total > 0:
            detection_rate = (hands_detected / total) * 100
            cv2.putText(display_frame, f"Detection: {detection_rate:.1f}%", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.putText(display_frame, f"Frames: {total}", 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    def get_current_frame_base64(self):
        """Get current frame as base64 for web interface"""
        if self.current_frame is None:
            return None
        
        _, buffer = cv2.imencode('.jpg', self.current_frame, 
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{frame_base64}"
    
    def get_latest_detection_result(self):
        """Get latest detection analysis"""
        return self.current_detection_result
    
    def stop(self):
        """Stop video stream processing"""
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        
        if self.cap:
            self.cap.release()
        
        self.hands.close()
        self.pose.close()
        print("🛑 Video stream stopped")

# Global video stream handler instance
video_stream = BJJVideoStreamHandler()