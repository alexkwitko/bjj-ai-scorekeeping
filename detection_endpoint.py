"""
REAL Detection Endpoint - Uses TRAINED MODEL
Connects to our actual 301KB trained model
"""

import cv2
import mediapipe as mp
import numpy as np
import base64
import io
from PIL import Image
from typing import Dict, List, Tuple, Optional
import logging
import os

# Import our real training pipeline
from real_training_pipeline import RealBJJTrainingPipeline

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_selfie_segmentation = mp.solutions.selfie_segmentation

hands = mp_hands.Hands(
    static_image_mode=False,  # Video mode for better tracking
    max_num_hands=2,
    min_detection_confidence=0.7,  # Higher confidence for better accuracy
    min_tracking_confidence=0.5,   # Lower tracking for responsiveness
    model_complexity=1             # Higher complexity for better accuracy
)

pose = mp_pose.Pose(
    static_image_mode=False,  # Video mode for better tracking
    model_complexity=1,       # Good balance of speed and accuracy
    enable_segmentation=False,
    min_detection_confidence=0.7,  # Higher confidence 
    min_tracking_confidence=0.5    # Better tracking
)

segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=0)

# Initialize our REAL trained model
try:
    real_model = RealBJJTrainingPipeline()
    if real_model.load_latest_model():
        logger.info("✅ REAL trained model loaded successfully!")
        logger.info(f"Model has {len(real_model.label_map)} trained gestures")
        MODEL_LOADED = True
    else:
        logger.warning("❌ No trained model found - using fallback")
        real_model = None
        MODEL_LOADED = False
except Exception as e:
    logger.error(f"❌ Failed to load trained model: {e}")
    real_model = None
    MODEL_LOADED = False

def detect_fingers(image_data):
    """
    REAL detection using TRAINED MODEL
    Takes base64 image, uses our 301KB trained model for gesture detection
    """
    try:
        # Remove data URL prefix if present
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to OpenCV format
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe for hands
        hand_results = hands.process(rgb_frame)
        
        # Process for pose (arm detection)
        pose_results = pose.process(rgb_frame)
        
        response = {
            'hand_detected': False,
            'fingers': 0,
            'confidence': 0.0,
            'gesture_type': 'none',
            'all_fingers': [],
            'landmarks': [],
            'arm_side': None,
            'bracelet_detected': False,
            'bracelet_color': None,
            'watch_detected': False,
            'watch_color': None,
            'pose_detected': False,
            # Model information
            'model_loaded': MODEL_LOADED,
            'model_prediction': False,
            'trained_gestures': list(real_model.label_map.keys()) if MODEL_LOADED and real_model else [],
            # Debug data
            'debug_handedness': [],
            'debug_colors': '',
            'debug_wrist_region': '',
            'debug_pose_data': {}
        }
        
        # Process hand detection
        if hand_results.multi_hand_landmarks:
            response['hand_detected'] = True
            
            # Collect debug handedness info
            if hand_results.multi_handedness:
                print(f"DEBUG: Found {len(hand_results.multi_handedness)} handedness classifications")
                for i, handedness in enumerate(hand_results.multi_handedness):
                    classification = handedness.classification[0]
                    debug_info = {
                        'hand': i,
                        'label': classification.label,
                        'confidence': classification.score
                    }
                    response['debug_handedness'].append(debug_info)
                    print(f"  Hand {i}: {classification.label} (confidence: {classification.score:.3f})")
            
            for i, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                # Count fingers for this hand
                finger_count = count_fingers_for_hand(hand_landmarks, frame.shape)
                response['all_fingers'].append(finger_count)
                
                # Get hand classification (Left/Right) - simplified and more reliable
                if hand_results.multi_handedness and i < len(hand_results.multi_handedness):
                    hand_classification = hand_results.multi_handedness[i].classification[0]
                    hand_label = hand_classification.label
                    confidence = hand_classification.score
                    
                    print(f"DEBUG: Processing hand {i}: {hand_label} with confidence {confidence:.3f}")
                    
                    # MediaPipe labels are from camera perspective (mirrored)
                    # For camera feed, flip the label to match user's perspective
                    if confidence > 0.5:  # Lower confidence threshold for better responsiveness
                        # Flip the label for user's perspective
                        if hand_label == 'Left':
                            response['arm_side'] = 'Right'  # User's right hand appears on left in camera
                        else:
                            response['arm_side'] = 'Left'   # User's left hand appears on right in camera
                        print(f"DEBUG: Set arm_side to {response['arm_side']} (flipped from {hand_label})")
                    else:
                        # Fallback: use wrist position relative to image center
                        wrist_x = hand_landmarks.landmark[0].x
                        response['arm_side'] = 'Right' if wrist_x < 0.5 else 'Left'  # Flipped for camera
                        print(f"DEBUG: Low confidence, using position fallback: {response['arm_side']}")
                
                # Store landmarks for visualization
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.append({
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z
                    })
                response['landmarks'].append(landmarks)
                
                # Detect bracelet and watch on wrist area - with debug info
                bracelet_result = detect_bracelet_watch(hand_landmarks, rgb_frame, debug=True)
                if bracelet_result['bracelet_detected'] or bracelet_result['watch_detected']:
                    response.update(bracelet_result)
                
                # Add debug info for wrist analysis
                if 'debug_info' in bracelet_result:
                    response['debug_colors'] = bracelet_result['debug_info'].get('colors', '')
                    response['debug_wrist_region'] = bracelet_result['debug_info'].get('region_size', '')
            
            # Use maximum finger count and improve gesture recognition
            if response['all_fingers']:
                response['fingers'] = max(response['all_fingers'])
                response['confidence'] = 0.85
                
                # Get the hand with max fingers for gesture analysis
                max_finger_hand_idx = response['all_fingers'].index(max(response['all_fingers']))
                max_finger_landmarks = hand_results.multi_hand_landmarks[max_finger_hand_idx]
                
                # USE REAL TRAINED MODEL for gesture detection
                if MODEL_LOADED and real_model:
                    try:
                        # Use our trained model to predict gesture
                        predicted_gesture, model_confidence = real_model.predict_gesture(frame)
                        
                        if predicted_gesture != 'no_hand' and predicted_gesture != 'error':
                            response['gesture_type'] = predicted_gesture
                            response['confidence'] = model_confidence
                            response['model_prediction'] = True
                            logger.info(f"🎯 REAL MODEL: {predicted_gesture} (confidence: {model_confidence:.3f})")
                        else:
                            # Fallback to finger count
                            response['gesture_type'] = f"{response['fingers']}_fingers"
                            response['model_prediction'] = False
                    except Exception as e:
                        logger.error(f"Model prediction error: {e}")
                        response['gesture_type'] = f"{response['fingers']}_fingers"
                        response['model_prediction'] = False
                else:
                    # No model - fallback to basic finger count
                    response['gesture_type'] = f"{response['fingers']}_fingers"
                    response['model_prediction'] = False
                
                print(f"DEBUG: Detected {response['fingers']} fingers, gesture: {response['gesture_type']}")
        
        # Check pose detection for debug
        if pose_results.pose_landmarks:
            response['pose_detected'] = True
            response['debug_pose_data'] = {
                'landmarks_found': True,
                'visibility_scores': 'Available'
            }
        
        # Add visual overlay data for drawing
        response['visual_overlays'] = create_visual_overlays(hand_results, pose_results, frame.shape)
        
        return response
        
    except Exception as e:
        return {
            'hand_detected': False,
            'fingers': 0,
            'confidence': 0.0,
            'gesture_type': 'error',
            'error': str(e),
            'visual_overlays': {'landmarks': [], 'connections': [], 'circles': [], 'rectangles': [], 'texts': []}
        }

def create_visual_overlays(hand_results, pose_results, frame_shape) -> Dict:
    """Create visual overlay data for drawing landmarks and connections"""
    h, w = frame_shape[:2]
    
    overlays = {
        'landmarks': [],      # Points to draw
        'connections': [],    # Lines to draw
        'circles': [],       # Circles to draw
        'rectangles': [],    # Rectangles to draw
        'texts': []          # Text labels to draw
    }
    
    try:
        # Hand landmarks and connections
        if hand_results.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                # Add hand landmarks
                for j, landmark in enumerate(hand_landmarks.landmark):
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    overlays['landmarks'].append({
                        'x': x, 'y': y, 'type': 'hand', 'index': j, 'hand': i
                    })
                
                # Add hand connections (MediaPipe hand skeleton)
                hand_connections = [
                    # Thumb
                    [0, 1], [1, 2], [2, 3], [3, 4],
                    # Index finger  
                    [0, 5], [5, 6], [6, 7], [7, 8],
                    # Middle finger
                    [0, 9], [9, 10], [10, 11], [11, 12],
                    # Ring finger
                    [0, 13], [13, 14], [14, 15], [15, 16],
                    # Pinky
                    [0, 17], [17, 18], [18, 19], [19, 20]
                ]
                
                for connection in hand_connections:
                    start_idx, end_idx = connection
                    start = hand_landmarks.landmark[start_idx]
                    end = hand_landmarks.landmark[end_idx]
                    
                    overlays['connections'].append({
                        'x1': int(start.x * w), 'y1': int(start.y * h),
                        'x2': int(end.x * w), 'y2': int(end.y * h),
                        'type': 'hand', 'hand': i
                    })
                
                # Add wrist circle for bracelet/watch detection area
                wrist = hand_landmarks.landmark[0]
                wrist_x, wrist_y = int(wrist.x * w), int(wrist.y * h)
                overlays['circles'].append({
                    'x': wrist_x, 'y': wrist_y, 'radius': 30,
                    'type': 'wrist', 'hand': i
                })
                
                # Add hand label
                hand_label = 'Left' if hand_results.multi_handedness[i].classification[0].label == 'Right' else 'Right'
                overlays['texts'].append({
                    'x': wrist_x - 20, 'y': wrist_y - 40,
                    'text': f'{hand_label} Hand', 'type': 'hand_label'
                })
        
        # Pose landmarks (if detected)
        if pose_results.pose_landmarks:
            # Add key pose landmarks
            key_points = [
                (mp_pose.PoseLandmark.LEFT_SHOULDER, 'L_Shoulder'),
                (mp_pose.PoseLandmark.RIGHT_SHOULDER, 'R_Shoulder'),
                (mp_pose.PoseLandmark.LEFT_ELBOW, 'L_Elbow'),
                (mp_pose.PoseLandmark.RIGHT_ELBOW, 'R_Elbow'),
                (mp_pose.PoseLandmark.LEFT_WRIST, 'L_Wrist'),
                (mp_pose.PoseLandmark.RIGHT_WRIST, 'R_Wrist')
            ]
            
            for landmark_idx, label in key_points:
                landmark = pose_results.pose_landmarks.landmark[landmark_idx]
                if landmark.visibility > 0.5:  # Only show visible landmarks
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    overlays['landmarks'].append({
                        'x': x, 'y': y, 'type': 'pose', 'label': label
                    })
            
            # Add arm connections
            arm_connections = [
                # Left arm
                (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW),
                (mp_pose.PoseLandmark.LEFT_ELBOW, mp_pose.PoseLandmark.LEFT_WRIST),
                # Right arm  
                (mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW),
                (mp_pose.PoseLandmark.RIGHT_ELBOW, mp_pose.PoseLandmark.RIGHT_WRIST)
            ]
            
            for start_idx, end_idx in arm_connections:
                start = pose_results.pose_landmarks.landmark[start_idx]
                end = pose_results.pose_landmarks.landmark[end_idx]
                
                if start.visibility > 0.5 and end.visibility > 0.5:
                    overlays['connections'].append({
                        'x1': int(start.x * w), 'y1': int(start.y * h),
                        'x2': int(end.x * w), 'y2': int(end.y * h),
                        'type': 'pose'
                    })
    
    except Exception as e:
        print(f"Error creating visual overlays: {e}")
    
    return overlays

def count_fingers_for_hand(landmarks, frame_shape):
    """Count fingers for a single hand using landmark positions"""
    
    # Fingertip and base landmarks
    TIP_IDS = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
    BASE_IDS = [3, 6, 10, 14, 18]  # Corresponding base joints
    
    finger_count = 0
    
    # Check each finger
    for i in range(5):
        tip = landmarks.landmark[TIP_IDS[i]]
        base = landmarks.landmark[BASE_IDS[i]]
        
        if i == 0:  # Thumb - check x coordinate
            if tip.x > base.x:  # Right hand
                if abs(tip.x - base.x) > 0.05:
                    finger_count += 1
            else:  # Left hand
                if abs(tip.x - base.x) > 0.05:
                    finger_count += 1
        else:  # Other fingers - check y coordinate
            if tip.y < base.y:  # Finger is up
                finger_count += 1
    
    return finger_count

def detect_referee_gesture(hand_landmarks, finger_count: int) -> Dict:
    """
    Detect specific referee gestures beyond just finger counting
    """
    try:
        # Get key landmark positions
        landmarks = hand_landmarks.landmark
        
        # Finger tip positions (normalized coordinates)
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]  
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        
        # Finger base positions for angle analysis
        thumb_mcp = landmarks[2]
        index_mcp = landmarks[5]
        middle_mcp = landmarks[9]
        ring_mcp = landmarks[13]
        pinky_mcp = landmarks[17]
        
        wrist = landmarks[0]
        
        result = {
            'gesture': 'none',
            'confidence': 0.5
        }
        
        # Analyze finger positions and configurations
        if finger_count == 0:
            # Check if it's a true fist or just low fingers
            if is_closed_fist(landmarks):
                result['gesture'] = 'closed_fist'
                result['confidence'] = 0.9
        
        elif finger_count == 1:
            # Could be thumbs up, index pointing, or just 1 finger
            if is_thumbs_up(landmarks):
                result['gesture'] = 'advantage'  # IBJJF advantage signal
                result['confidence'] = 0.85
            elif is_index_pointing(landmarks):
                result['gesture'] = '1_finger'
                result['confidence'] = 0.8
            else:
                result['gesture'] = '1_finger'  # Default for 1 finger
                result['confidence'] = 0.7
                
        elif finger_count == 2:
            # Could be peace sign, two points, or penalty signal
            if is_peace_sign(landmarks):
                result['gesture'] = '2_points'
                result['confidence'] = 0.85
            elif is_penalty_signal(landmarks):
                result['gesture'] = 'penalty'
                result['confidence'] = 0.8
                
        elif finger_count == 3:
            result['gesture'] = '3_points'
            result['confidence'] = 0.8
            
        elif finger_count == 4:
            result['gesture'] = '4_points'  
            result['confidence'] = 0.8
            
        elif finger_count == 5:
            # Could be stop, disqualification, or open hand
            if is_stop_gesture(landmarks):
                result['gesture'] = 'stop'
                result['confidence'] = 0.9
            else:
                result['gesture'] = 'open_hand'
                result['confidence'] = 0.7
        
        return result
        
    except Exception as e:
        return {'gesture': 'error', 'confidence': 0.0}

def is_closed_fist(landmarks) -> bool:
    """Check if hand is in a closed fist position"""
    # All fingertips should be below their respective MCPs
    fingertips = [4, 8, 12, 16, 20]
    bases = [2, 5, 9, 13, 17]
    
    closed_count = 0
    for tip, base in zip(fingertips, bases):
        if tip == 4:  # Thumb - check x direction
            if abs(landmarks[tip].x - landmarks[base].x) < 0.03:
                closed_count += 1
        else:  # Other fingers - check y direction
            if landmarks[tip].y > landmarks[base].y:
                closed_count += 1
    
    return closed_count >= 4  # At least 4 fingers closed

def is_thumbs_up(landmarks) -> bool:
    """Check for thumbs up gesture"""
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]
    wrist = landmarks[0]
    
    # Thumb should be extended upward
    thumb_up = thumb_tip.y < thumb_mcp.y < wrist.y
    
    # Other fingers should be closed
    other_fingers_closed = 0
    fingertips = [8, 12, 16, 20]
    bases = [5, 9, 13, 17]
    
    for tip, base in zip(fingertips, bases):
        if landmarks[tip].y > landmarks[base].y:
            other_fingers_closed += 1
    
    return thumb_up and other_fingers_closed >= 3

def is_index_pointing(landmarks) -> bool:
    """Check for index finger pointing gesture"""
    index_tip = landmarks[8]
    index_mcp = landmarks[5]
    
    # Index should be extended
    index_extended = index_tip.y < index_mcp.y
    
    # Other fingers (except thumb) should be closed
    other_closed = 0
    fingertips = [12, 16, 20]
    bases = [9, 13, 17]
    
    for tip, base in zip(fingertips, bases):
        if landmarks[tip].y > landmarks[base].y:
            other_closed += 1
    
    return index_extended and other_closed >= 2

def is_peace_sign(landmarks) -> bool:
    """Check for peace sign (index and middle extended)"""
    index_tip = landmarks[8]
    middle_tip = landmarks[12] 
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    
    # Index and middle should be extended
    index_up = index_tip.y < index_mcp.y
    middle_up = middle_tip.y < middle_mcp.y
    
    # Ring and pinky should be closed
    ring_closed = landmarks[16].y > landmarks[13].y
    pinky_closed = landmarks[20].y > landmarks[17].y
    
    return index_up and middle_up and ring_closed and pinky_closed

def is_penalty_signal(landmarks) -> bool:
    """Check for penalty signal (specific two-finger configuration)"""
    # This would be a more specific referee signal
    # For now, same as peace sign but could be enhanced
    return is_peace_sign(landmarks)

def is_stop_gesture(landmarks) -> bool:
    """Check for stop gesture (open palm facing forward)"""
    # All fingers should be extended
    extended_count = 0
    fingertips = [4, 8, 12, 16, 20]
    bases = [2, 5, 9, 13, 17]
    
    for tip, base in zip(fingertips, bases):
        if tip == 4:  # Thumb
            if abs(landmarks[tip].x - landmarks[base].x) > 0.05:
                extended_count += 1
        else:  # Other fingers
            if landmarks[tip].y < landmarks[base].y:
                extended_count += 1
    
    return extended_count >= 4  # At least 4 fingers extended

def detect_bracelet_watch(hand_landmarks, frame: np.ndarray, debug: bool = False) -> Dict:
    """
    Detect bracelet and watch on wrist area
    Uses improved color analysis and shape detection
    """
    try:
        h, w, _ = frame.shape
        
        # Get wrist landmark (landmark 0) and nearby landmarks for better area detection  
        wrist = hand_landmarks.landmark[0]
        thumb_cmc = hand_landmarks.landmark[1]  # Thumb base
        index_mcp = hand_landmarks.landmark[5]  # Index base
        
        wrist_x = int(wrist.x * w)
        wrist_y = int(wrist.y * h)
        
        # Use forearm direction to better define wrist area
        thumb_x = int(thumb_cmc.x * w)
        thumb_y = int(thumb_cmc.y * h)
        index_x = int(index_mcp.x * w)
        index_y = int(index_mcp.y * h)
        
        # Calculate wrist width based on hand landmarks
        hand_width = abs(thumb_x - index_x)
        wrist_width = max(40, int(hand_width * 1.2))  # Wrist is usually wider
        
        # Define wrist area for analysis - more accurate region
        padding_x = wrist_width // 2
        padding_y = 25
        x1 = max(0, wrist_x - padding_x)
        y1 = max(0, wrist_y - padding_y)
        x2 = min(w, wrist_x + padding_x)
        y2 = min(h, wrist_y + padding_y + 15)  # Extend slightly down for bands
        
        # Extract wrist region
        wrist_region = frame[y1:y2, x1:x2]
        
        if wrist_region.size == 0 or wrist_region.shape[0] < 10 or wrist_region.shape[1] < 10:
            return {
                'bracelet_detected': False, 
                'watch_detected': False,
                'bracelet_color': None,
                'watch_color': None
            }
        
        # Analyze for accessories
        result = analyze_wrist_accessories_improved(wrist_region, debug=debug)
        
        # Add debug info if requested
        if debug:
            result['debug_info'] = {
                'region_size': f"{wrist_region.shape[1]}x{wrist_region.shape[0]}",
                'wrist_pos': f"({wrist_x}, {wrist_y})",
                'padding': f"{padding_x}x{padding_y}"
            }
        
        return result
        
    except Exception as e:
        return {
            'bracelet_detected': False, 
            'watch_detected': False,
            'bracelet_color': None,
            'watch_color': None
        }

def analyze_wrist_accessories_improved(wrist_region: np.ndarray, debug: bool = False) -> Dict:
    """
    Improved analysis for bracelet and watch detection using multiple methods
    """
    try:
        result = {
            'bracelet_detected': False,
            'bracelet_color': None,
            'watch_detected': False,
            'watch_color': None
        }
        
        # Convert to different color spaces for analysis
        hsv_region = cv2.cvtColor(wrist_region, cv2.COLOR_RGB2HSV)
        gray_region = cv2.cvtColor(wrist_region, cv2.COLOR_RGB2GRAY)
        
        # Method 1: Color analysis
        colors = get_dominant_colors(hsv_region)
        
        # Method 2: Edge detection for bands/straps
        edges = cv2.Canny(gray_region, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Method 3: Texture analysis - look for regular patterns (watch straps)
        texture_score = analyze_texture_patterns(gray_region)
        
        # Analyze colors with improved thresholds - lower requirements for better detection
        if debug:
            print(f"DEBUG: Analyzing {len(colors)} dominant colors")
        
        color_debug_info = []
        
        for color_hsv, percentage in colors:
            h, s, v = color_hsv
            if debug:
                print(f"DEBUG: Color HSV({h}, {s}, {v}) - {percentage:.1f}%")
            
            color_debug_info.append(f"HSV({h},{s},{v}): {percentage:.1f}%")
            
            # Watch detection - more permissive criteria
            is_metallic = (s < 60 and v > 80)  # Metallic surfaces - very relaxed
            is_dark_band = (s < 80 and v < 140)  # Dark watch bands - very relaxed  
            is_leather_brown = (0 <= h <= 40 and s > 15 and 30 <= v <= 200)  # Leather colors - much wider range
            is_silver_gray = (s < 40 and 80 <= v <= 220)  # Silver/gray metals - wider range
            
            if (is_metallic or is_dark_band or is_leather_brown or is_silver_gray) and percentage > 5:  # Much lower percentage
                if debug:
                    print(f"DEBUG: Potential watch detected - color: {hsv_to_color_name(color_hsv)}")
                result['watch_detected'] = True
                result['watch_color'] = hsv_to_color_name(color_hsv)
            
            # Bracelet detection - much more permissive for better detection
            is_colored_band = (s > 25 and percentage > 3)  # Colored materials - much lower requirements
            is_fabric_band = (15 <= h <= 170 and s > 20 and 50 <= v <= 240)  # Fabric colors - much wider range
            
            # Special detection for common bracelet colors - very permissive
            is_black_band = (v < 100 and s < 60 and percentage > 5)  # Black bands - relaxed
            is_white_band = (s < 50 and v > 120 and percentage > 4)  # White/silver bands - relaxed
            is_red_band = (h <= 20 or h >= 330) and s > 20 and percentage > 3  # Red bands - relaxed
            is_blue_band = (180 <= h <= 280 and s > 20 and percentage > 3)  # Blue bands - relaxed
            
            if (is_colored_band or is_fabric_band or is_black_band or is_white_band or is_red_band or is_blue_band):
                if debug:
                    print(f"DEBUG: Potential bracelet detected - color: {hsv_to_color_name(color_hsv)}")
                result['bracelet_detected'] = True  
                result['bracelet_color'] = hsv_to_color_name(color_hsv)
        
        # If we detect both, prefer the one with higher confidence
        if result['bracelet_detected'] and result['watch_detected']:
            # Watches typically have more structured patterns
            if texture_score > 0.5:
                result['bracelet_detected'] = False
                result['bracelet_color'] = None
            else:
                result['watch_detected'] = False  
                result['watch_color'] = None
        
        # Add debug info
        if debug:
            result['debug_info'] = {
                'colors': ' | '.join(color_debug_info[:3]),  # Top 3 colors
                'edge_density': f"{edge_density:.3f}",
                'texture_score': f"{texture_score:.3f}"
            }
        
        return result
        
    except Exception as e:
        return {
            'bracelet_detected': False,
            'bracelet_color': None,
            'watch_detected': False,
            'watch_color': None
        }

def analyze_texture_patterns(gray_region: np.ndarray) -> float:
    """
    Analyze texture patterns to help distinguish watches from bracelets
    """
    try:
        # Calculate local binary patterns or simple texture measures
        # Watches tend to have more regular, structured patterns
        
        # Simple approach: look for regular horizontal/vertical lines
        height, width = gray_region.shape
        
        # Horizontal line detection (watch bands often have horizontal patterns)
        horizontal_kernel = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])
        horizontal = cv2.filter2D(gray_region, -1, horizontal_kernel)
        
        # Vertical line detection  
        vertical_kernel = np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
        vertical = cv2.filter2D(gray_region, -1, vertical_kernel)
        
        # Calculate pattern strength
        h_score = np.mean(np.abs(horizontal))
        v_score = np.mean(np.abs(vertical))
        
        # Normalize to 0-1 range
        texture_score = min(1.0, (h_score + v_score) / 100.0)
        
        return texture_score
        
    except Exception:
        return 0.0

def get_dominant_colors(hsv_image: np.ndarray, k: int = 3) -> List[Tuple]:
    """
    Get dominant colors from HSV image using simple clustering
    """
    try:
        # Reshape image to be a list of pixels
        pixels = hsv_image.reshape((-1, 3))
        
        # Simple dominant color detection without sklearn
        # Group similar colors and count occurrences
        color_counts = {}
        total_pixels = len(pixels)
        
        for pixel in pixels:
            h, s, v = pixel
            # Group colors into bins to reduce noise
            h_bin = (h // 10) * 10
            s_bin = (s // 20) * 20  
            v_bin = (v // 20) * 20
            
            key = (h_bin, s_bin, v_bin)
            color_counts[key] = color_counts.get(key, 0) + 1
        
        # Sort by count and return top colors with percentages
        sorted_colors = sorted(color_counts.items(), key=lambda x: x[1], reverse=True)
        
        dominant_colors = []
        for (color, count) in sorted_colors[:k]:
            percentage = (count / total_pixels) * 100
            dominant_colors.append((color, percentage))
        
        return dominant_colors
        
    except Exception:
        return []

def hsv_to_color_name(hsv_color: Tuple[int, int, int]) -> str:
    """
    Convert HSV color to human-readable color name
    """
    h, s, v = hsv_color
    
    # If very low saturation, it's grayscale
    if s < 30:
        if v < 60:
            return 'Black'
        elif v < 150:
            return 'Gray'
        else:
            return 'White'
    
    # Color based on hue
    if h < 15 or h >= 345:
        return 'Red'
    elif h < 45:
        return 'Orange'
    elif h < 75:
        return 'Yellow'
    elif h < 135:
        return 'Green'
    elif h < 195:
        return 'Blue'
    elif h < 255:
        return 'Purple'
    elif h < 315:
        return 'Pink'
    else:
        return 'Red'