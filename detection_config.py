
# Optimized MediaPipe settings for production
HAND_DETECTION_CONFIG = {
    'static_image_mode': False,
    'max_num_hands': 2,
    'min_detection_confidence': 0.3,  # Lower for better detection
    'min_tracking_confidence': 0.2,
    'model_complexity': 1
}

POSE_DETECTION_CONFIG = {
    'static_image_mode': False,
    'model_complexity': 2,  # Higher complexity for better accuracy
    'smooth_landmarks': True,
    'enable_segmentation': False,
    'min_detection_confidence': 0.3,
    'min_tracking_confidence': 0.2
}

def preprocess_frame(frame):
    """Preprocess frame for better detection"""
    # Enhance contrast
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    # Denoise
    denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
    
    return denoised
