
import cv2
import numpy as np
import mediapipe as mp

class RefereeIsolator:
    """Isolate main referee from crowd and other officials"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        self.referee_history = []
        
    def find_referee(self, frame):
        """Find the main referee in frame"""
        h, w = frame.shape[:2]
        
        # Define center region where referee likely stands
        center_x = w // 2
        center_y = h // 2
        roi_size = min(w, h) // 3
        
        # Extract center region
        x1 = max(0, center_x - roi_size)
        x2 = min(w, center_x + roi_size)
        y1 = max(0, center_y - roi_size)
        y2 = min(h, center_y + roi_size)
        
        roi = frame[y1:y2, x1:x2]
        
        # Process ROI
        rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_roi)
        
        if results.pose_landmarks:
            # Check if person is standing (referee posture)
            if self._is_referee_posture(results.pose_landmarks):
                return {
                    'found': True,
                    'region': (x1, y1, x2, y2),
                    'confidence': 0.8,
                    'landmarks': results.pose_landmarks
                }
        
        return {'found': False}
    
    def _is_referee_posture(self, landmarks):
        """Check if pose matches referee (standing, arms free)"""
        # Referee is typically standing upright
        hip = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_HIP]
        shoulder = landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        
        # Standing if shoulders above hips in image
        return shoulder.y < hip.y
