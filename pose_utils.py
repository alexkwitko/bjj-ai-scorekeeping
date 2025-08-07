import mediapipe as mp
import cv2
import numpy as np
import math # Added for arm angle calculation

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

class FingerCounter:
    """Count fingers and detect referee arm with bracelet"""
    
    def __init__(self):
        # Default settings
        self.thumb_threshold = 25
        self.pip_threshold = 12
        self.dip_threshold = 8
        self.hand_confidence = 0.01  # ULTRA LOW for testing
        self.pose_confidence = 0.1
        self.wrist_threshold = 0.05
        self.bracelet_threshold = 0.005
        self.watch_threshold = 0.4
        self.debug_frequency = 30
        
        # Initialize MediaPipe Hands for finger counting - VIDEO MODE FOR CONTINUOUS TRACKING
        self.hands = mp_hands.Hands(
            static_image_mode=False,         # VIDEO MODE: Optimized for continuous video streams
            max_num_hands=4,                 # Support up to 4 hands (2 fighters, referee)
            min_detection_confidence=0.3,    # Balanced for real detection
            min_tracking_confidence=0.3,     # Balanced for stability
            model_complexity=1               # Higher complexity for better detection
        )
        
        # Initialize MediaPipe Pose for arm detection
        try:
            self.pose = mp_pose.Pose(
                static_image_mode=False,         # VIDEO MODE for continuous tracking
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.3,    # Balanced for real detection
                min_tracking_confidence=0.3      # Added tracking confidence
            )
            self.pose_available = True
            print("✅ MediaPipe Pose initialized successfully")
        except Exception as e:
            print(f"Warning: MediaPipe pose detection not available: {e}")
            self.pose_available = False
        
        # Cache for arm detection (improves responsiveness)
        self._last_arm_result = None
        self._last_arm_confidence = 0.0
        self._arm_result_count = 0
        self._arm_stable_threshold = 2  # Need 2 consistent detections
        
        # Bracelet detection parameters - support multiple colors
        # Black bracelet (what you're wearing)
        self.black_bracelet_lower = np.array([0, 0, 0])
        self.black_bracelet_upper = np.array([180, 255, 50])  # Low value for black
        
        # Green/yellow striped bracelet (IBJJF referee bracelet)
        self.green_yellow_bracelet_lower = np.array([35, 100, 100])  # Green-yellow range
        self.green_yellow_bracelet_upper = np.array([85, 255, 255])
        
        # Yellow-green stripe belt detection (dual-belt fighter)
        self.yellow_green_lower = np.array([35, 100, 100])  # Yellow-green color range
        self.yellow_green_upper = np.array([85, 255, 255])
        
        print("✅ FingerCounter initialized with distance-optimized settings")
    
    def update_settings(self, settings):
        """Update detection settings dynamically"""
        if 'thumb_threshold' in settings:
            self.thumb_threshold = settings['thumb_threshold']
        if 'pip_threshold' in settings:
            self.pip_threshold = settings['pip_threshold']
        if 'dip_threshold' in settings:
            self.dip_threshold = settings['dip_threshold']
        if 'hand_confidence' in settings:
            self.hand_confidence = settings['hand_confidence']
        if 'pose_confidence' in settings:
            self.pose_confidence = settings['pose_confidence']
        if 'wrist_threshold' in settings:
            self.wrist_threshold = settings['wrist_threshold']
        if 'bracelet_threshold' in settings:
            self.bracelet_threshold = settings['bracelet_threshold']
        if 'watch_threshold' in settings:
            self.watch_threshold = settings['watch_threshold']
        if 'debug_frequency' in settings:
            self.debug_frequency = settings['debug_frequency']
    
    def _preprocess_for_distance(self, frame):
        """Preprocess frame to improve hand detection at distance"""
        try:
            # Apply contrast enhancement
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge channels
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            # Slight sharpening for distant objects
            kernel = np.array([[-1,-1,-1],
                              [-1, 9,-1],
                              [-1,-1,-1]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)
            
            # Balance between enhanced and original
            result = cv2.addWeighted(enhanced, 0.7, sharpened, 0.3, 0)
            
            return result
        except:
            # If preprocessing fails, return original
            return frame

    def count_fingers(self, frame):
        """Count fingers and return proper dict format for production"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with static image mode for single frame detection
            results = self.hands.process(rgb_frame)
            
            # Standard response format
            response = {
                'hand_detected': False,
                'fingers': 0,
                'confidence': 0.0,
                'gesture_type': 'none',
                'arm_position': 'unknown',
                'hands_count': 0,
                'all_fingers': [],
                'referee_arm': None,
                'bracelet_detected': False,
                'watch_detected': False
            }
            
            if results.multi_hand_landmarks:
                response['hand_detected'] = True
                response['hands_count'] = len(results.multi_hand_landmarks)
                
                finger_counts = []
                for hand_landmarks in results.multi_hand_landmarks:
                    count = self._count_fingers_for_hand(hand_landmarks, frame.shape)
                    finger_counts.append(count)
                
                response['all_fingers'] = finger_counts
                
                if finger_counts:
                    response['fingers'] = max(finger_counts)
                    
                    # IBJJF compliant gestures only
                    # Note: Advantage is L-shape (thumb + index), not closed fist
                    # But for simple detection, we'll keep 0 fingers as a placeholder
                    if response['fingers'] == 0:
                        response['gesture_type'] = 'no_points'  # Closed fist = no scoring
                    elif response['fingers'] == 2:
                        response['gesture_type'] = '2_points'
                    elif response['fingers'] == 3:
                        response['gesture_type'] = '3_points'  
                    elif response['fingers'] == 4:
                        response['gesture_type'] = '4_points'
                    elif response['fingers'] == 5:
                        response['gesture_type'] = 'stop'  # Open hand = stop
                    else:
                        response['gesture_type'] = 'invalid'  # 1 finger not valid in IBJJF
                    
                    response['confidence'] = 0.8
                    
            return response
            
        except Exception as e:
            return {
                'hand_detected': False,
                'fingers': 0,
                'confidence': 0.0,
                'gesture_type': 'error',
                'arm_position': 'unknown',
                'error': str(e)
            }
    def _count_fingers_for_hand(self, landmarks, frame_shape):
        """Count fingers for a single hand - IMPROVED VERSION"""
        try:
            h, w, _ = frame_shape
            
            # Get fingertip landmarks
            fingertips = [
                mp_hands.HandLandmark.THUMB_TIP,
                mp_hands.HandLandmark.INDEX_FINGER_TIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                mp_hands.HandLandmark.RING_FINGER_TIP,
                mp_hands.HandLandmark.PINKY_TIP
            ]
            
            # Get reference joints for comparison
            reference_joints = [
                mp_hands.HandLandmark.THUMB_MCP,  # Use MCP for thumb, not IP
                mp_hands.HandLandmark.INDEX_FINGER_PIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
                mp_hands.HandLandmark.RING_FINGER_PIP,
                mp_hands.HandLandmark.PINKY_PIP
            ]
            
            finger_count = 0
            
            # Define DIP joints for additional accuracy
            dip_joints = [
                mp_hands.HandLandmark.THUMB_IP,  # Use IP for thumb
                mp_hands.HandLandmark.INDEX_FINGER_DIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_DIP,
                mp_hands.HandLandmark.RING_FINGER_DIP,
                mp_hands.HandLandmark.PINKY_DIP
            ]
            
            for i, (tip, ref_joint, dip_joint) in enumerate(zip(fingertips, reference_joints, dip_joints)):
                if i == 0:  # Thumb - Special distance-based detection
                    tip_x = landmarks.landmark[tip].x * w
                    tip_y = landmarks.landmark[tip].y * h
                    ip_x = landmarks.landmark[dip_joint].x * w  # IP joint for thumb
                    ip_y = landmarks.landmark[dip_joint].y * h
                    
                    # Calculate Euclidean distance between tip and IP
                    thumb_distance = ((tip_x - ip_x)**2 + (tip_y - ip_y)**2)**0.5
                    
                    # Calculate hand size for adaptive thresholds
                    wrist_x = landmarks.landmark[mp_hands.HandLandmark.WRIST].x * w
                    wrist_y = landmarks.landmark[mp_hands.HandLandmark.WRIST].y * h
                    middle_tip_x = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].x * w
                    middle_tip_y = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y * h
                    hand_size = ((middle_tip_x - wrist_x)**2 + (middle_tip_y - wrist_y)**2)**0.5
                    
                    # Use custom thumb threshold
                    if thumb_distance > self.thumb_threshold:
                        finger_count += 1
                        
                else:  # Other fingers - Adaptive thresholds
                    tip_y = landmarks.landmark[tip].y * h
                    pip_y = landmarks.landmark[ref_joint].y * h  # PIP joint
                    dip_y = landmarks.landmark[dip_joint].y * h  # DIP joint
                    
                    # Calculate adaptive thresholds based on hand size
                    wrist_x = landmarks.landmark[mp_hands.HandLandmark.WRIST].x * w
                    wrist_y = landmarks.landmark[mp_hands.HandLandmark.WRIST].y * h
                    middle_tip_x = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].x * w
                    middle_tip_y = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y * h
                    hand_size = ((middle_tip_x - wrist_x)**2 + (middle_tip_y - wrist_y)**2)**0.5
                    
                    # Use custom thresholds
                    # Both conditions must be true for finger to count as raised
                    if (tip_y < (pip_y - self.pip_threshold)) and (tip_y < (dip_y - self.dip_threshold)):
                        finger_count += 1
            
            return finger_count
            
        except Exception as e:
            print(f"❌ Error counting fingers for hand: {e}")
            return 0

    def detect_referee_arm_with_bracelet(self, frame):
        """Detect which arm has the bracelet"""
        if not self.pose_available:
            return None, 0.0
            
        # Track frame count for debug output
        if not hasattr(self, '_frame_count'):
            self._frame_count = 0
        self._frame_count += 1
            
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe Pose
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return None, 0.0
            
            # Get landmarks
            landmarks = results.pose_landmarks.landmark
            h, w, _ = frame.shape
            
            # Convert landmarks to pixel coordinates with validation
            # FIX: Swap left and right because webcam is mirrored
            left_wrist_landmark = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]  # SWAPPED
            right_wrist_landmark = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]   # SWAPPED
            
            left_wrist = (int(left_wrist_landmark.x * w), int(left_wrist_landmark.y * h))
            right_wrist = (int(right_wrist_landmark.x * w), int(right_wrist_landmark.y * h))
            
            # Validate wrist positions and confidence - use custom threshold
            left_valid = (left_wrist_landmark.visibility > self.wrist_threshold and
                         0 < left_wrist[0] < w and 0 < left_wrist[1] < h)
            right_valid = (right_wrist_landmark.visibility > self.wrist_threshold and
                          0 < right_wrist[0] < w and 0 < right_wrist[1] < h)
            
            # DEBUG: Print wrist positions (LESS FREQUENT)
            if self._frame_count % 30 == 0:  # Only print every 30 frames (1 second at 30fps)
                print(f"🔍 WRIST DEBUG (Frame {self._frame_count}):")
                print(f"   Left wrist: {left_wrist} (confidence: {left_wrist_landmark.visibility:.3f}) Valid: {left_valid}")
                print(f"   Right wrist: {right_wrist} (confidence: {right_wrist_landmark.visibility:.3f}) Valid: {right_valid}")
            
            # Check for multiple bracelet types (only on valid wrists)
            # 1. Check for black bracelet (most common for right hand)
            left_black = self._detect_black_bracelet(frame, left_wrist) if left_valid else 0.0
            right_black = self._detect_black_bracelet(frame, right_wrist) if right_valid else 0.0
            
            # 2. Check for watch (typically on left hand - should NOT count as bracelet)
            left_watch = self._detect_watch(frame, left_wrist) if left_valid else 0.0
            right_watch = self._detect_watch(frame, right_wrist) if right_valid else 0.0
            
            # 3. Check for green/yellow bracelet (IBJJF official)
            left_color = self._detect_green_yellow_bracelet(frame, left_wrist) if left_valid else 0.0
            right_color = self._detect_green_yellow_bracelet(frame, right_wrist) if right_valid else 0.0
            
            # 4. Check for any bright/colorful objects (general detection)
            left_general = self._detect_bright_object(frame, left_wrist) if left_valid else 0.0
            right_general = self._detect_bright_object(frame, right_wrist) if right_valid else 0.0
            
            # MUTUAL EXCLUSION: Watch OR bracelet, never both
            if left_watch > self.watch_threshold:  # If watch detected, completely disable bracelet
                print(f"⌚ Watch detected on left hand ({left_watch:.3f}) - DISABLING bracelet detection")
                left_black = 0.0  # Complete suppression
                left_color = 0.0
            elif left_watch > self.watch_threshold * 0.75:  # Medium confidence - reduce bracelet
                print(f"⌚ Possible watch on left hand ({left_watch:.3f}) - reducing bracelet")
                left_black *= 0.3
                left_color *= 0.5
            
            if right_watch > self.watch_threshold:  # If watch detected, completely disable bracelet
                print(f"⌚ Watch detected on right hand ({right_watch:.3f}) - DISABLING bracelet detection")
                right_black = 0.0  # Complete suppression
                right_color = 0.0
            elif right_watch > self.watch_threshold * 0.75:  # Medium confidence - reduce bracelet
                print(f"⌚ Possible watch on right hand ({right_watch:.3f}) - reducing bracelet")
                right_black *= 0.3
                right_color *= 0.5
            
            # Take the maximum detection from bracelet methods (not watch)
            left_bracelet = max(left_black, left_color)
            right_bracelet = max(right_black, right_color)
            
            # Only print detection results every 30 frames
            if self._frame_count % 30 == 0:
                print(f"🔍 Detection results:")
                print(f"   Left - Black: {left_black:.3f}, Watch: {left_watch:.3f}, Color: {left_color:.3f}, General: {left_general:.3f}")
                print(f"   Right - Black: {right_black:.3f}, Watch: {right_watch:.3f}, Color: {right_color:.3f}, General: {right_general:.3f}")
            
            # Combine bracelet detections (but not watch)
            left_total = left_bracelet  # Don't add general detection if watch present
            right_total = right_bracelet
            
            # Only add general detection if no watch detected
            if left_watch < 0.1:
                left_total = max(left_bracelet, left_general * 0.3)
            if right_watch < 0.1:
                right_total = max(right_bracelet, right_general * 0.3)
            
            if self._frame_count % 30 == 0:
                print(f"🔍 Enhanced detection - Left total: {left_total:.3f}, Right total: {right_total:.3f}")
                print(f"🔍 Valid wrists - Left: {left_valid}, Right: {right_valid}")
            
            # FAST ARM SWITCHING: Determine which arm has the bracelet
            threshold = self.bracelet_threshold  # Use custom threshold
            current_arm = None
            current_confidence = 0.0
            
            # Determine current detection
            if left_total > right_total and left_total > threshold and left_valid:
                current_arm = 'left'
                current_confidence = left_total
            elif right_total > left_total and right_total > threshold and right_valid:
                current_arm = 'right'
                current_confidence = right_total
            elif left_valid and right_valid:
                # If both wrists valid but no clear bracelet, use hand position
                # Check which hand is raised (higher Y position = raised)
                if left_wrist[1] < right_wrist[1] - 50:  # Left hand significantly higher
                    current_arm = 'left'
                    current_confidence = 0.4
                elif right_wrist[1] < left_wrist[1] - 50:  # Right hand significantly higher
                    current_arm = 'right'
                    current_confidence = 0.4
                else:
                    # Use whichever has any detection at all
                    if left_total > 0 or right_total > 0:
                        current_arm = 'left' if left_total > right_total else 'right'
                        current_confidence = max(left_total, right_total, 0.3)
            
            # FAST SWITCHING: Update immediately if confidence is high or different arm
            if current_arm:
                if current_confidence > 0.15:  # High confidence - switch immediately
                    self._last_arm_result = current_arm
                    self._last_arm_confidence = current_confidence
                    self._arm_result_count = self._arm_stable_threshold
                    print(f"✅ {current_arm.upper()} arm detected (high confidence: {current_confidence:.3f})")
                    return current_arm, current_confidence
                elif self._last_arm_result != current_arm:
                    # Different arm detected - switch faster
                    self._last_arm_result = current_arm
                    self._last_arm_confidence = current_confidence
                    self._arm_result_count = 1
                    print(f"🔄 Switching to {current_arm.upper()} arm (confidence: {current_confidence:.3f})")
                    return current_arm, current_confidence
                else:
                    # Same arm - return cached result
                    print(f"✅ Maintaining {current_arm.upper()} arm (cached)")
                    return current_arm, max(current_confidence, self._last_arm_confidence)
            
            # Fallback: Return last known result if available
            if self._last_arm_result:
                print(f"🔄 Using cached {self._last_arm_result.upper()} arm")
                return self._last_arm_result, self._last_arm_confidence * 0.5  # Faster decay
            
            print(f"❌ No arm detected")
            return None, 0.0
                
        except Exception as e:
            print(f"❌ Error detecting referee arm with bracelet: {e}")
            return None, 0.0

    def _detect_green_yellow_bracelet(self, image, wrist_pos):
        """Detect green/yellow bracelet around wrist position"""
        try:
            # Define region around wrist
            x, y = wrist_pos
            h, w = image.shape[:2]
            
            # Create region of interest around wrist
            roi_size = 50
            x1 = max(0, x - roi_size)
            y1 = max(0, y - roi_size)
            x2 = min(w, x + roi_size)
            y2 = min(h, y + roi_size)
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0
            
            # Convert to HSV
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Detect green/yellow color (bracelet)
            bracelet_mask = cv2.inRange(hsv_roi, self.green_yellow_bracelet_lower, self.green_yellow_bracelet_upper)
            
            # Calculate ratio of green/yellow pixels
            total_pixels = roi.shape[0] * roi.shape[1]
            bracelet_pixels = cv2.countNonZero(bracelet_mask)
            bracelet_ratio = bracelet_pixels / total_pixels if total_pixels > 0 else 0.0
            
            return bracelet_ratio
            
        except Exception as e:
            print(f"❌ Error detecting green/yellow bracelet: {e}")
            return 0.0
    
    def _detect_black_bracelet(self, image, wrist_pos):
        """Detect black bracelet/watch/wristband around wrist position"""
        try:
            # Define region around wrist
            x, y = wrist_pos
            h, w = image.shape[:2]
            
            # Create smaller, more focused region of interest around wrist
            roi_size = 40  # Reduced from 50 to be more focused
            x1 = max(0, x - roi_size)
            y1 = max(0, y - roi_size)
            x2 = min(w, x + roi_size)
            y2 = min(h, y + roi_size)
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0
            
            # Convert to HSV
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # IMPROVED black detection for bracelets (not too strict)
            # Detect dark objects that could be bracelets
            black_mask = cv2.inRange(hsv_roi, 
                                    np.array([0, 0, 0]),      # Lower bound
                                    np.array([180, 120, 60]))  # Increased upper bound to catch more dark objects
            
            # Apply morphological operations to connect black regions
            # Use horizontal kernel to detect bracelet-like bands
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))  # Horizontal band kernel
            black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)
            
            # Detect contours to find bracelet-like shapes
            contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Look for contours that could be bracelets (reasonable size)
            bracelet_pixels = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                # Get bounding rectangle to check shape
                x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
                
                # Bracelet should be:
                # 1. Reasonable size (not too small, not too large)
                # 2. Thick horizontal band (width > height, and height > 8 pixels)
                # 3. Not too thin (avoid watch straps)
                if (50 < area < 2000 and 
                    w_rect > h_rect * 1.2 and  # Horizontal band
                    h_rect > 8 and             # Thick enough to be bracelet
                    h_rect < 30):              # Not too thick
                    bracelet_pixels += area
                    print(f"📿 Bracelet-like shape detected (w:{w_rect}, h:{h_rect}, area:{area})")
            
            # Calculate ratio of black bracelet-like pixels
            total_pixels = roi.shape[0] * roi.shape[1]
            black_ratio = bracelet_pixels / total_pixels if total_pixels > 0 else 0.0
            
            # Much lower threshold to catch more bracelets
            return black_ratio if black_ratio > 0.005 else 0.0  # Minimum 0.5% coverage (reduced from 1%)
            
        except Exception as e:
            print(f"❌ Error detecting black bracelet: {e}")
            return 0.0
    
    def _detect_watch(self, image, wrist_pos):
        """Detect watch on wrist - MUCH MORE SPECIFIC to avoid bracelet confusion"""
        try:
            # Define region around wrist
            x, y = wrist_pos
            h, w = image.shape[:2]
            
            # Smaller ROI for more precise detection
            roi_size = 50  # Reduced for more precise detection
            x1 = max(0, x - roi_size)
            y1 = max(0, y - roi_size)
            x2 = min(w, x + roi_size)
            y2 = min(h, y + roi_size)
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0
            
            watch_score = 0.0
            
            # Method 1: Detect THIN dark bands (watch straps are thin, bracelets are thick)
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Detect dark colors
            dark_mask = cv2.inRange(hsv_roi, 
                                   np.array([0, 0, 0]), 
                                   np.array([180, 255, 80]))  # Dark colors
            
            # Look for THIN horizontal bands (watch straps)
            # Use thin horizontal kernel to detect thin bands
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 2))  # Thin horizontal
            dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours and check if they're thin bands
            contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            thin_band_found = False
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if 50 < area < 800:  # Small area for thin strap
                    # Get bounding rectangle
                    x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
                    # Check if it's a thin horizontal band (width > height)
                    if w_rect > h_rect * 2 and h_rect < 15:  # Thin horizontal band
                        thin_band_found = True
                        watch_score += 0.3
                        print(f"⌚ Thin watch strap detected (w:{w_rect}, h:{h_rect})")
                        break
            
            # Method 2: Detect circular watch faces (MOST IMPORTANT)
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Detect circles (watch faces) - more strict parameters
            circles = cv2.HoughCircles(gray_roi, cv2.HOUGH_GRADIENT, 1, 20,
                                      param1=50, param2=35, minRadius=8, maxRadius=25)
            
            if circles is not None and len(circles[0]) > 0:
                watch_score += 0.6  # Higher weight for circular face
                print(f"⌚ Watch face detected (circular)")
            
            # Method 3: Detect metallic/reflective surfaces (watch cases)
            metallic_mask = cv2.inRange(hsv_roi, 
                                       np.array([0, 0, 100]),     # Low saturation, high brightness
                                       np.array([180, 40, 255]))   # Any hue, very low sat, high brightness
            
            metallic_ratio = cv2.countNonZero(metallic_mask) / (roi.shape[0] * roi.shape[1])
            if metallic_ratio > 0.08:  # Higher threshold for metallic
                watch_score += 0.2
            
            # Method 4: Check for rectangular/square watch faces
            edges = cv2.Canny(gray_roi, 30, 100)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if 50 < area < 1000:  # Smaller area for watch face
                    # Approximate contour to polygon
                    approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                    # Check if rectangular (4 corners)
                    if len(approx) == 4:
                        x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
                        # Check if it's roughly square (watch face)
                        if 0.7 < w_rect/h_rect < 1.3:
                            watch_score += 0.3
                            print(f"⌚ Square watch face detected")
                            break
            
            # BRACELET vs WATCH DISCRIMINATION:
            # If we detect a thick dark band (bracelet-like), reduce watch score
            thick_band_mask = cv2.inRange(hsv_roi, 
                                         np.array([0, 0, 0]), 
                                         np.array([180, 255, 80]))
            
            # Use thick horizontal kernel to detect thick bands (bracelets)
            thick_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 8))  # Thick horizontal
            thick_band_mask = cv2.morphologyEx(thick_band_mask, cv2.MORPH_CLOSE, thick_kernel)
            
            thick_contours, _ = cv2.findContours(thick_band_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in thick_contours:
                area = cv2.contourArea(contour)
                if area > 200:  # Large area
                    x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
                    # Check if it's a thick horizontal band (bracelet-like)
                    if w_rect > h_rect * 1.5 and h_rect > 10:  # Thick horizontal band
                        print(f"⚠️ Thick band detected (bracelet-like) - reducing watch score")
                        watch_score *= 0.3  # Significantly reduce watch score
                        break
            
            return min(watch_score, 1.0)  # Cap at 1.0
            
        except Exception as e:
            print(f"❌ Error detecting watch: {e}")
            return 0.0
    
    def _detect_bright_object(self, image, wrist_pos):
        """Detect any bright/colorful object around wrist (fallback for bracelet detection)"""
        try:
            # Define region around wrist
            x, y = wrist_pos
            h, w = image.shape[:2]
            
            # Create region of interest around wrist
            roi_size = 60  # Slightly larger than bracelet detection
            x1 = max(0, x - roi_size)
            y1 = max(0, y - roi_size)
            x2 = min(w, x + roi_size)
            y2 = min(h, y + roi_size)
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0
            
            # Convert to HSV
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Detect bright/saturated colors (any colorful object like bracelets, watches, etc.)
            # High saturation (colorful) objects
            saturation_threshold = cv2.inRange(hsv_roi[:,:,1], 100, 255)  # High saturation
            
            # Bright objects
            brightness_threshold = cv2.inRange(hsv_roi[:,:,2], 150, 255)  # High brightness
            
            # Combine saturation and brightness
            combined_mask = cv2.bitwise_or(saturation_threshold, brightness_threshold)
            
            # Calculate ratio of bright/colorful pixels
            total_pixels = roi.shape[0] * roi.shape[1]
            bright_pixels = cv2.countNonZero(combined_mask)
            bright_ratio = bright_pixels / total_pixels if total_pixels > 0 else 0.0
            
            return bright_ratio
            
        except Exception as e:
            print(f"❌ Error detecting bright object: {e}")
            return 0.0

    def detect_yellow_green_stripe(self, image):
        """Detect yellow-green stripe belt (dual-belt fighter)"""
        try:
            # Convert BGR to HSV
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Detect yellow-green color (stripe belt)
            yellow_green_mask = cv2.inRange(hsv, self.yellow_green_lower, self.yellow_green_upper)
            
            # Calculate area
            total_area = image.shape[0] * image.shape[1]
            threshold = 0.001  # 0.1% of image area
            
            yellow_green_ratio = cv2.countNonZero(yellow_green_mask) / total_area
            
            if yellow_green_ratio > threshold:
                return {'yellow_green_stripe': yellow_green_ratio}
            else:
                return {}
            
        except Exception as e:
            print(f"❌ Error detecting yellow-green stripe: {e}")
            return {}

    def detect_fighter_positions(self, image):
        """Detect positions of fighters based on yellow-green stripe belt"""
        try:
            # Split image into left and right halves
            h, w = image.shape[:2]
            left_half = image[:, :w//2]
            right_half = image[:, w//2:]
            
            # Detect yellow-green stripe in each half
            left_stripe = self.detect_yellow_green_stripe(left_half)
            right_stripe = self.detect_yellow_green_stripe(right_half)
            
            fighter_positions = {}
            
            # Map yellow-green stripe to dual-belt fighter
            # The fighter with yellow-green stripe is the dual-belt fighter
            
            if 'yellow_green_stripe' in left_stripe:
                fighter_positions['dual_belt_fighter'] = 'left'
            elif 'yellow_green_stripe' in right_stripe:
                fighter_positions['dual_belt_fighter'] = 'right'
            
            return fighter_positions
            
        except Exception as e:
            print(f"❌ Error detecting fighter positions: {e}")
            return {}

    def analyze_frame(self, frame):
        """Complete frame analysis: fingers, referee arm, fighter positions, watch detection, and referee/fighter identification"""
        try:
            # Count fingers
            finger_counts = self.count_fingers(frame)
            
            # Detect referee arm with bracelet (this includes watch detection internally)
            referee_arm, arm_confidence = self.detect_referee_arm_with_bracelet(frame)
            
            # Also get watch detection status separately for UI
            watch_detected, watch_arm = self._get_watch_detection_status(frame)
            
            # Detect fighter positions
            fighter_positions = self.detect_fighter_positions(frame)
            
            # Detect referee and fighters comprehensively
            referee_fighter_info = self.detect_referee_and_fighters(frame)
            
            # Detect referee gestures for match control
            referee_gestures = self.detect_referee_gestures(frame)
            
            return {
                'finger_counts': finger_counts,
                'referee_arm': referee_arm,
                'arm_confidence': arm_confidence,
                'fighter_positions': fighter_positions,
                'watch_detected': watch_detected,
                'watch_arm': watch_arm,
                'referee_detected': referee_fighter_info['referee_detected'],
                'fighters_detected': referee_fighter_info['fighters_detected'],
                'referee_info': referee_fighter_info['referee_info'],
                'fighter_info': referee_fighter_info['fighter_info'],
                'hand_mapping': referee_fighter_info['hand_mapping'],
                'referee_gesture': referee_gestures['gesture'],
                'gesture_confidence': referee_gestures['confidence'],
                'gesture_details': referee_gestures['details']
            }
            
        except Exception as e:
            print(f"❌ Error analyzing frame: {e}")
            return {
                'finger_counts': [],
                'referee_arm': None,
                'arm_confidence': 0.0,
                'fighter_positions': {},
                'watch_detected': False,
                'watch_arm': 'None',
                'referee_detected': False,
                'fighters_detected': False,
                'referee_info': None,
                'fighter_info': None,
                'hand_mapping': None
            }
    
    def detect_referee_gestures(self, frame):
        """
        Detect referee gestures for match control
        Returns gesture type and confidence
        """
        try:
            # Convert frame for analysis
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)
            
            if not results.pose_landmarks:
                return {
                    'gesture': 'none',
                    'confidence': 0.0,
                    'details': 'No pose detected'
                }
            
            # Get pose landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Get key points
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW]
            right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW]
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
            
            # Check for raised arms (referee signaling)
            left_raised = left_wrist.y < left_shoulder.y
            right_raised = right_wrist.y < right_shoulder.y
            
            # Detect specific gestures
            gesture_info = self._analyze_referee_gestures(
                left_raised, right_raised, left_wrist, right_wrist, 
                left_shoulder, right_shoulder, left_elbow, right_elbow
            )
            
            return gesture_info
            
        except Exception as e:
            print(f"Error in referee gesture detection: {e}")
            return {
                'gesture': 'none',
                'confidence': 0.0,
                'details': f'Error: {str(e)}'
            }
    
    def _analyze_referee_gestures(self, left_raised, right_raised, left_wrist, right_wrist, 
                                 left_shoulder, right_shoulder, left_elbow, right_elbow):
        """
        Analyze referee gestures for match control
        """
        try:
            # Calculate arm angles and positions
            left_arm_angle = self._calculate_arm_angle(left_shoulder, left_elbow, left_wrist)
            right_arm_angle = self._calculate_arm_angle(right_shoulder, right_elbow, right_wrist)
            
            # Check for specific gestures
            
            # 1. START MATCH gesture: Both arms raised high, palms facing forward
            if left_raised and right_raised:
                left_height = left_shoulder.y - left_wrist.y
                right_height = right_shoulder.y - right_wrist.y
                
                if left_height > 0.3 and right_height > 0.3:
                    return {
                        'gesture': 'start_match',
                        'confidence': min(left_height, right_height),
                        'details': 'Both arms raised high - Start match signal'
                    }
            
            # 2. STOP MATCH gesture: Arms crossed or both arms down
            if not left_raised and not right_raised:
                # Check if arms are crossed
                if abs(left_wrist.x - right_wrist.x) < 0.1:
                    return {
                        'gesture': 'stop_match',
                        'confidence': 0.8,
                        'details': 'Arms crossed - Stop match signal'
                    }
                else:
                    return {
                        'gesture': 'stop_match',
                        'confidence': 0.6,
                        'details': 'Both arms down - Stop match signal'
                    }
            
            # 3. PAUSE MATCH gesture: One arm raised, one down
            if left_raised and not right_raised:
                return {
                    'gesture': 'pause_match',
                    'confidence': 0.7,
                    'details': 'Left arm raised - Pause match signal'
                }
            elif right_raised and not left_raised:
                return {
                    'gesture': 'pause_match',
                    'confidence': 0.7,
                    'details': 'Right arm raised - Pause match signal'
                }
            
            # 4. ADVANTAGE gesture: One finger raised
            # This will be detected by the finger counting system
            
            # 5. FIGHTERS TO CENTER gesture: Arms pointing to center
            if left_raised and right_raised:
                # Check if both arms are pointing inward
                if left_wrist.x > left_shoulder.x and right_wrist.x < right_shoulder.x:
                    return {
                        'gesture': 'fighters_to_center',
                        'confidence': 0.6,
                        'details': 'Arms pointing to center - Fighters to center signal'
                    }
            
            return {
                'gesture': 'none',
                'confidence': 0.0,
                'details': 'No specific gesture detected'
            }
            
        except Exception as e:
            print(f"Error analyzing referee gestures: {e}")
            return {
                'gesture': 'none',
                'confidence': 0.0,
                'details': f'Error: {str(e)}'
            }
    
    def _calculate_arm_angle(self, shoulder, elbow, wrist):
        """
        Calculate the angle of an arm
        """
        try:
            # Calculate vectors
            upper_arm = (elbow.x - shoulder.x, elbow.y - shoulder.y)
            forearm = (wrist.x - elbow.x, wrist.y - elbow.y)
            
            # Calculate dot product
            dot_product = upper_arm[0] * forearm[0] + upper_arm[1] * forearm[1]
            
            # Calculate magnitudes
            upper_mag = (upper_arm[0]**2 + upper_arm[1]**2)**0.5
            forearm_mag = (forearm[0]**2 + forearm[1]**2)**0.5
            
            if upper_mag == 0 or forearm_mag == 0:
                return 0
            
            # Calculate angle
            cos_angle = dot_product / (upper_mag * forearm_mag)
            cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]
            angle = math.acos(cos_angle)
            
            return angle
            
        except Exception as e:
            print(f"Error calculating arm angle: {e}")
            return 0

    def _get_watch_detection_status(self, frame):
        """Get watch detection status for UI display"""
        if not self.pose_available:
            return False, 'None'
            
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe Pose
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return False, 'None'
            
            # Get wrist landmarks
            landmarks = results.pose_landmarks.landmark
            h, w, _ = frame.shape
            
            # Get wrist positions
            left_wrist_landmark = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist_landmark = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
            
            left_wrist = (int(left_wrist_landmark.x * w), int(left_wrist_landmark.y * h))
            right_wrist = (int(right_wrist_landmark.x * w), int(right_wrist_landmark.y * h))
            
            # Check if wrists are valid - VERY LOW threshold for detection
            left_valid = (left_wrist_landmark.visibility > 0.1 and 
                         0 < left_wrist[0] < w and 0 < left_wrist[1] < h)
            right_valid = (right_wrist_landmark.visibility > 0.1 and 
                          0 < right_wrist[0] < w and 0 < right_wrist[1] < h)
            
            # Check for watch on each wrist
            left_watch = self._detect_watch(frame, left_wrist) if left_valid else 0.0
            right_watch = self._detect_watch(frame, right_wrist) if right_valid else 0.0
            
            # Determine which arm has watch
            if left_watch > 0.3:  # Higher threshold for reliable watch detection
                return True, 'left'
            elif right_watch > 0.3:
                return True, 'right'
            else:
                return False, 'None'
                
        except Exception as e:
            print(f"❌ Error getting watch detection status: {e}")
            return False, 'None'

    def detect_referee_and_fighters(self, frame):
        """
        Comprehensive detection of referee and fighters
        Returns detailed information about referee, fighters, and hand mapping
        """
        try:
            # Convert frame for analysis
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)
            
            if not results.pose_landmarks:
                return {
                    'referee_detected': False,
                    'fighters_detected': False,
                    'referee_info': None,
                    'fighter_info': None,
                    'hand_mapping': None
                }
            
            # Detect referee
            referee_info = self._identify_referee(frame, results.pose_landmarks)
            
            # Detect fighters
            fighter_info = self._identify_fighters(frame, results.pose_landmarks)
            
            # Map hands to fighters
            hand_mapping = self._map_hands_to_fighters(referee_info, fighter_info)
            
            return {
                'referee_detected': referee_info is not None,
                'fighters_detected': len(fighter_info) > 0,
                'referee_info': referee_info,
                'fighter_info': fighter_info,
                'hand_mapping': hand_mapping
            }
            
        except Exception as e:
            print(f"Error in referee/fighter detection: {e}")
            return {
                'referee_detected': False,
                'fighters_detected': False,
                'referee_info': None,
                'fighter_info': None,
                'hand_mapping': None
            }
    
    def _identify_referee(self, frame, pose_landmarks):
        """
        Identify referee based on clothing, position, and pose
        """
        try:
            # Get referee clothing detection
            clothing_info = self._detect_referee_clothing(frame)
            
            # Get referee pose analysis
            pose_info = self._analyze_referee_pose(pose_landmarks)
            
            # Combine information to identify referee
            if clothing_info['referee_likelihood'] > 0.6 or pose_info['referee_likelihood'] > 0.7:
                return {
                    'position': pose_info['position'],
                    'clothing': clothing_info,
                    'pose': pose_info,
                    'confidence': max(clothing_info['referee_likelihood'], pose_info['referee_likelihood']),
                    'arm_raised': pose_info['arm_raised'],
                    'raised_arm': pose_info['raised_arm']
                }
            
            return None
            
        except Exception as e:
            print(f"Error identifying referee: {e}")
            return None
    
    def _detect_referee_clothing(self, frame):
        """
        Detect referee clothing patterns and colors
        """
        try:
            # Convert to HSV for better color detection
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Detect referee shirt (usually white or light colored)
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 30, 255])
            white_mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Detect dark pants/shorts
            lower_dark = np.array([0, 0, 0])
            upper_dark = np.array([180, 255, 100])
            dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)
            
            # Calculate clothing ratios
            total_pixels = frame.shape[0] * frame.shape[1]
            white_ratio = np.sum(white_mask > 0) / total_pixels
            dark_ratio = np.sum(dark_mask > 0) / total_pixels
            
            # Referee typically has light top and dark bottom
            referee_likelihood = 0.0
            if white_ratio > 0.1 and dark_ratio > 0.05:
                referee_likelihood = min(white_ratio * 2 + dark_ratio, 1.0)
            
            return {
                'white_ratio': white_ratio,
                'dark_ratio': dark_ratio,
                'referee_likelihood': referee_likelihood,
                'clothing_detected': referee_likelihood > 0.3
            }
            
        except Exception as e:
            print(f"Error detecting referee clothing: {e}")
            return {
                'white_ratio': 0.0,
                'dark_ratio': 0.0,
                'referee_likelihood': 0.0,
                'clothing_detected': False
            }
    
    def _analyze_referee_pose(self, pose_landmarks):
        """
        Analyze pose to identify referee characteristics
        """
        try:
            # Get key landmarks
            left_shoulder = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_SHOULDER]
            left_elbow = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_ELBOW]
            right_elbow = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_ELBOW]
            left_wrist = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_WRIST]
            right_wrist = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_WRIST]
            
            # Check for raised arms (referee signaling)
            left_raised = left_wrist.y < left_shoulder.y
            right_raised = right_wrist.y < right_shoulder.y
            
            # Determine which arm is raised
            raised_arm = None
            if left_raised and not right_raised:
                raised_arm = 'left'
            elif right_raised and not left_raised:
                raised_arm = 'right'
            elif left_raised and right_raised:
                # Both raised, check which is higher
                if left_wrist.y < right_wrist.y:
                    raised_arm = 'left'
                else:
                    raised_arm = 'right'
            
            # Calculate referee likelihood based on pose
            referee_likelihood = 0.0
            if left_raised or right_raised:
                referee_likelihood = 0.8  # High likelihood if arms are raised
            
            # Determine position (center, left, right)
            center_x = (left_shoulder.x + right_shoulder.x) / 2
            if center_x < 0.4:
                position = 'left'
            elif center_x > 0.6:
                position = 'right'
            else:
                position = 'center'
            
            return {
                'position': position,
                'arm_raised': left_raised or right_raised,
                'raised_arm': raised_arm,
                'left_raised': left_raised,
                'right_raised': right_raised,
                'referee_likelihood': referee_likelihood
            }
            
        except Exception as e:
            print(f"Error analyzing referee pose: {e}")
            return {
                'position': 'unknown',
                'arm_raised': False,
                'raised_arm': None,
                'left_raised': False,
                'right_raised': False,
                'referee_likelihood': 0.0
            }
    
    def _identify_fighters(self, frame, pose_landmarks):
        """
        Identify fighters and their characteristics
        """
        try:
            fighters = []
            
            # Detect multiple people in frame
            people = self._detect_people(frame)
            
            for person in people:
                fighter_info = self._analyze_fighter(frame, person)
                if fighter_info:
                    fighters.append(fighter_info)
            
            return fighters
            
        except Exception as e:
            print(f"Error identifying fighters: {e}")
            return []
    
    def _detect_people(self, frame):
        """
        Detect multiple people in the frame
        """
        try:
            # Use MediaPipe Pose to detect multiple people
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)
            
            if results.pose_landmarks:
                # For now, assume one person per frame
                # In a real implementation, you'd use MediaPipe's multi-person detection
                return [results.pose_landmarks]
            
            return []
            
        except Exception as e:
            print(f"Error detecting people: {e}")
            return []
    
    def _analyze_fighter(self, frame, pose_landmarks):
        """
        Analyze individual fighter characteristics
        """
        try:
            # Get gi color
            gi_color = self._detect_gi_color(frame, pose_landmarks)
            
            # Detect belt status
            belt_info = self._detect_belt_status(frame, pose_landmarks)
            
            # Determine fighter type
            fighter_type = self._determine_fighter_type(gi_color, belt_info)
            
            return {
                'gi_color': gi_color,
                'belt_info': belt_info,
                'fighter_type': fighter_type,
                'position': self._get_fighter_position(pose_landmarks),
                'confidence': min(gi_color['confidence'], belt_info['confidence'])
            }
            
        except Exception as e:
            print(f"Error analyzing fighter: {e}")
            return None
    
    def _detect_gi_color(self, frame, pose_landmarks):
        """
        Detect gi color (white, blue, etc.)
        """
        try:
            # Get torso region
            torso_region = self._get_torso_region(frame, pose_landmarks)
            
            if torso_region is None:
                return {'color': 'unknown', 'confidence': 0.0}
            
            # Convert to HSV
            hsv_region = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)
            
            # Detect white gi
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 30, 255])
            white_mask = cv2.inRange(hsv_region, lower_white, upper_white)
            white_ratio = np.sum(white_mask > 0) / (white_mask.shape[0] * white_mask.shape[1])
            
            # Detect blue gi
            lower_blue = np.array([100, 50, 50])
            upper_blue = np.array([130, 255, 255])
            blue_mask = cv2.inRange(hsv_region, lower_blue, upper_blue)
            blue_ratio = np.sum(blue_mask > 0) / (blue_mask.shape[0] * blue_mask.shape[1])
            
            # Determine dominant color
            if white_ratio > 0.3:
                return {'color': 'white', 'confidence': white_ratio, 'ratio': white_ratio}
            elif blue_ratio > 0.2:
                return {'color': 'blue', 'confidence': blue_ratio, 'ratio': blue_ratio}
            else:
                return {'color': 'unknown', 'confidence': max(white_ratio, blue_ratio), 'ratio': max(white_ratio, blue_ratio)}
                
        except Exception as e:
            print(f"Error detecting gi color: {e}")
            return {'color': 'unknown', 'confidence': 0.0}
    
    def _get_torso_region(self, frame, pose_landmarks):
        """
        Extract torso region for gi color analysis
        """
        try:
            # Get torso landmarks
            left_shoulder = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_SHOULDER]
            left_hip = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_HIP]
            right_hip = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_HIP]
            
            # Calculate bounding box
            x_coords = [left_shoulder.x, right_shoulder.x, left_hip.x, right_hip.x]
            y_coords = [left_shoulder.y, right_shoulder.y, left_hip.y, right_hip.y]
            
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            
            # Convert to pixel coordinates
            h, w = frame.shape[:2]
            x1 = int(x_min * w)
            x2 = int(x_max * w)
            y1 = int(y_min * h)
            y2 = int(y_max * h)
            
            # Ensure valid coordinates
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            if x2 > x1 and y2 > y1:
                return frame[y1:y2, x1:x2]
            
            return None
            
        except Exception as e:
            print(f"Error getting torso region: {e}")
            return None
    
    def _detect_belt_status(self, frame, pose_landmarks):
        """
        Detect if fighter has dual belt (yellow-green stripe)
        """
        try:
            # Get waist region
            waist_region = self._get_waist_region(frame, pose_landmarks)
            
            if waist_region is None:
                return {'dual_belt': False, 'confidence': 0.0}
            
            # Convert to HSV
            hsv_region = cv2.cvtColor(waist_region, cv2.COLOR_BGR2HSV)
            
            # Detect yellow-green stripe
            lower_yellow_green = np.array([35, 50, 50])
            upper_yellow_green = np.array([85, 255, 255])
            yellow_green_mask = cv2.inRange(hsv_region, lower_yellow_green, upper_yellow_green)
            
            # Calculate ratio
            total_pixels = yellow_green_mask.shape[0] * yellow_green_mask.shape[1]
            yellow_green_ratio = np.sum(yellow_green_mask > 0) / total_pixels
            
            # Determine if dual belt is present
            dual_belt = yellow_green_ratio > 0.1  # Threshold for stripe detection
            
            return {
                'dual_belt': dual_belt,
                'confidence': yellow_green_ratio,
                'ratio': yellow_green_ratio
            }
            
        except Exception as e:
            print(f"Error detecting belt status: {e}")
            return {'dual_belt': False, 'confidence': 0.0}
    
    def _get_waist_region(self, frame, pose_landmarks):
        """
        Extract waist region for belt analysis
        """
        try:
            # Get waist landmarks
            left_hip = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_HIP]
            right_hip = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_HIP]
            
            # Calculate waist region
            center_x = (left_hip.x + right_hip.x) / 2
            center_y = (left_hip.y + right_hip.y) / 2
            
            # Convert to pixel coordinates
            h, w = frame.shape[:2]
            x = int(center_x * w)
            y = int(center_y * h)
            
            # Define region size
            region_size = 50
            x1 = max(0, x - region_size)
            y1 = max(0, y - region_size)
            x2 = min(w, x + region_size)
            y2 = min(h, y + region_size)
            
            if x2 > x1 and y2 > y1:
                return frame[y1:y2, x1:x2]
            
            return None
            
        except Exception as e:
            print(f"Error getting waist region: {e}")
            return None
    
    def _determine_fighter_type(self, gi_color, belt_info):
        """
        Determine fighter type based on gi color and belt status
        """
        if belt_info['dual_belt']:
            return 'dual_belt_fighter'
        else:
            return 'single_belt_fighter'
    
    def _get_fighter_position(self, pose_landmarks):
        """
        Get fighter position (left, center, right)
        """
        try:
            left_shoulder = pose_landmarks.landmark[self.pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = pose_landmarks.landmark[self.pose.PoseLandmark.RIGHT_SHOULDER]
            
            center_x = (left_shoulder.x + right_shoulder.x) / 2
            
            if center_x < 0.4:
                return 'left'
            elif center_x > 0.6:
                return 'right'
            else:
                return 'center'
                
        except Exception as e:
            print(f"Error getting fighter position: {e}")
            return 'unknown'
    
    def _map_hands_to_fighters(self, referee_info, fighter_info):
        """
        Map referee hands to specific fighters
        """
        try:
            if not referee_info or not fighter_info:
                return None
            
            # Find dual belt fighter
            dual_belt_fighter = None
            single_belt_fighter = None
            
            for fighter in fighter_info:
                if fighter['fighter_type'] == 'dual_belt_fighter':
                    dual_belt_fighter = fighter
                else:
                    single_belt_fighter = fighter
            
            # Map hands based on referee arm
            hand_mapping = {}
            
            if referee_info['raised_arm'] == 'left':
                hand_mapping['left_hand'] = {
                    'target_fighter': 'dual_belt_fighter',
                    'fighter_info': dual_belt_fighter,
                    'points_target': 'Fighter 2 (Dual Belt)'
                }
                hand_mapping['right_hand'] = {
                    'target_fighter': 'single_belt_fighter',
                    'fighter_info': single_belt_fighter,
                    'points_target': 'Fighter 1 (Single Belt)'
                }
            elif referee_info['raised_arm'] == 'right':
                hand_mapping['left_hand'] = {
                    'target_fighter': 'single_belt_fighter',
                    'fighter_info': single_belt_fighter,
                    'points_target': 'Fighter 1 (Single Belt)'
                }
                hand_mapping['right_hand'] = {
                    'target_fighter': 'dual_belt_fighter',
                    'fighter_info': dual_belt_fighter,
                    'points_target': 'Fighter 2 (Dual Belt)'
                }
            
            return hand_mapping
            
        except Exception as e:
            print(f"Error mapping hands to fighters: {e}")
            return None

# Global instance with better error handling
try:
    finger_counter = FingerCounter()
    print("✅ Global finger_counter initialized successfully")
except Exception as e:
    print(f"❌ Warning: Could not initialize finger counter: {e}")
    finger_counter = None

def count_fingers(frame):
    """Count fingers in frame"""
    if finger_counter is None:
        print("❌ finger_counter is None - initialization failed")
        return {
            'hand_detected': False,
            'fingers': 0,
            'confidence': 0.0,
            'gesture_type': 'error',
            'arm_position': 'unknown',
            'error': 'finger_counter not initialized'
        }
    return finger_counter.count_fingers(frame)

def detect_referee_arm_with_bracelet(frame):
    """Detect referee arm with bracelet"""
    if finger_counter is None:
        return None, 0.0
    return finger_counter.detect_referee_arm_with_bracelet(frame)

def detect_yellow_green_stripe(image):
    """Detect yellow-green stripe belt"""
    if finger_counter is None:
        return {}
    return finger_counter.detect_yellow_green_stripe(image)

def detect_fighter_positions(image):
    """Detect fighter positions"""
    if finger_counter is None:
        return {}
    return finger_counter.detect_fighter_positions(image)

def analyze_frame(frame):
    """Complete frame analysis"""
    if finger_counter is None:
        return {
            'finger_counts': [],
            'referee_arm': None,
            'arm_confidence': 0.0,
            'fighter_positions': {}
        }
    return finger_counter.analyze_frame(frame)
