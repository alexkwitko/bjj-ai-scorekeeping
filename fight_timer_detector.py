"""
Fight Timer Detection System for BJJ Competition Videos
Uses OCR to detect on-screen fight timers and automatically segment fight footage
"""

import cv2
import numpy as np
import pytesseract
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import logging
from datetime import timedelta
import json

@dataclass
class TimerDetection:
    timestamp_ms: int
    fight_time_seconds: int
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    text_detected: str
    timer_format: str  # "MM:SS", "M:SS", "SS", etc.

@dataclass
class FightSegment:
    start_time_ms: int
    end_time_ms: int
    duration_ms: int
    fight_duration_seconds: int
    confidence: float
    timer_detections: List[TimerDetection]

class FightTimerDetector:
    """
    Detects fight timers in BJJ competition videos using OCR
    Common timer formats: 5:00, 4:59, 10:00, 6:00, etc.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Timer patterns (MM:SS or M:SS format)
        self.timer_patterns = [
            r'\b([0-9]{1,2}):([0-5][0-9])\b',  # M:SS or MM:SS (0-59 seconds)
            r'\b([0-9]{1,2})\.([0-5][0-9])\b',  # M.SS or MM.SS format
            r'\b([0-9]{1,2})\s*:\s*([0-5][0-9])\b',  # Spaced format
            r'\b([0-9]{1,2})\s*\.\s*([0-5][0-9])\b',  # Spaced dot format
        ]
        
        # Common BJJ fight durations (in seconds)
        self.common_fight_durations = [
            300,   # 5:00 - Adult matches
            360,   # 6:00 - Masters/Senior matches  
            480,   # 8:00 - Absolute/Open weight
            600,   # 10:00 - Special matches
            240,   # 4:00 - Some tournaments
            420,   # 7:00 - Some formats
        ]
        
        # Timer region detection (where timers usually appear)
        self.timer_regions = [
            (0.0, 0.0, 1.0, 0.2),    # Top of screen
            (0.0, 0.8, 1.0, 0.2),    # Bottom of screen
            (0.7, 0.0, 0.3, 0.3),    # Top right corner
            (0.0, 0.0, 0.3, 0.3),    # Top left corner
        ]
        
        # OCR configuration
        self.ocr_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789:.'
        
    def detect_timer_in_frame(self, frame: np.ndarray, 
                             timestamp_ms: int) -> List[TimerDetection]:
        """
        Detect timer in a single video frame
        
        Args:
            frame: Video frame as numpy array
            timestamp_ms: Frame timestamp in milliseconds
            
        Returns:
            List of timer detections found in frame
        """
        detections = []
        frame_height, frame_width = frame.shape[:2]
        
        # Try different timer regions
        for region in self.timer_regions:
            x1 = int(region[0] * frame_width)
            y1 = int(region[1] * frame_height)
            x2 = int((region[0] + region[2]) * frame_width)
            y2 = int((region[1] + region[3]) * frame_height)
            
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
                
            # Preprocess ROI for OCR
            processed_roi = self._preprocess_for_ocr(roi)
            
            # Run OCR
            try:
                text = pytesseract.image_to_string(processed_roi, config=self.ocr_config).strip()
                
                # Look for timer patterns
                timer_detection = self._parse_timer_text(text, timestamp_ms, (x1, y1, x2-x1, y2-y1))
                if timer_detection:
                    detections.append(timer_detection)
                    
            except Exception as e:
                self.logger.debug(f"OCR failed for region {region}: {e}")
                continue
                
        return detections
    
    def _preprocess_for_ocr(self, roi: np.ndarray) -> np.ndarray:
        """Preprocess image region for better OCR accuracy"""
        
        # Convert to grayscale if needed
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()
        
        # Resize for better OCR (minimum 100 pixels height)
        if gray.shape[0] < 100:
            scale_factor = 100 / gray.shape[0]
            new_width = int(gray.shape[1] * scale_factor)
            gray = cv2.resize(gray, (new_width, 100), interpolation=cv2.INTER_CUBIC)
        
        # Enhance contrast
        enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        
        # Try multiple thresholding methods
        thresholded_versions = []
        
        # Binary threshold
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresholded_versions.append(binary)
        
        # Inverted binary
        _, binary_inv = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        thresholded_versions.append(binary_inv)
        
        # Adaptive threshold
        adaptive = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY, 11, 2)
        thresholded_versions.append(adaptive)
        
        # Return the version with highest white pixel percentage (likely text)
        white_percentages = [np.sum(img == 255) / img.size for img in thresholded_versions]
        best_idx = np.argmax(white_percentages)
        
        return thresholded_versions[best_idx]
    
    def _parse_timer_text(self, text: str, timestamp_ms: int, 
                         bbox: Tuple[int, int, int, int]) -> Optional[TimerDetection]:
        """Parse OCR text to extract timer information"""
        
        text = text.strip()
        if not text:
            return None
            
        # Try each timer pattern
        for pattern in self.timer_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                try:
                    minutes = int(match[0])
                    seconds = int(match[1])
                    
                    # Validate reasonable timer values
                    if minutes > 15 or seconds > 59:  # Max 15 minutes seems reasonable
                        continue
                        
                    fight_time_seconds = minutes * 60 + seconds
                    
                    # Check if this matches common fight durations
                    confidence = self._calculate_timer_confidence(fight_time_seconds, text)
                    
                    if confidence > 0.3:  # Minimum confidence threshold
                        timer_format = f"{minutes}:{seconds:02d}"
                        
                        return TimerDetection(
                            timestamp_ms=timestamp_ms,
                            fight_time_seconds=fight_time_seconds,
                            confidence=confidence,
                            bbox=bbox,
                            text_detected=text,
                            timer_format=timer_format
                        )
                        
                except (ValueError, IndexError):
                    continue
                    
        return None
    
    def _calculate_timer_confidence(self, fight_time_seconds: int, text: str) -> float:
        """Calculate confidence score for timer detection"""
        
        confidence = 0.0
        
        # Higher confidence for common fight durations
        for duration in self.common_fight_durations:
            if abs(fight_time_seconds - duration) <= 5:  # Within 5 seconds
                confidence += 0.5
                break
        
        # Higher confidence for valid timer ranges
        if 60 <= fight_time_seconds <= 600:  # 1-10 minutes
            confidence += 0.3
        elif 30 <= fight_time_seconds <= 60:   # 30s-1min (overtime?)
            confidence += 0.2
        
        # Text quality indicators
        text_clean = re.sub(r'[^\d:]', '', text)
        if len(text_clean) >= 3:  # At least "M:S" format
            confidence += 0.2
        
        # Penalty for too much extra text (likely false positive)
        if len(text) > 10:
            confidence -= 0.2
            
        return max(0.0, min(1.0, confidence))
    
    def detect_fight_segments(self, video_path: str, 
                             sample_interval_seconds: float = 2.0) -> List[FightSegment]:
        """
        Analyze entire video to detect fight segments based on timer
        
        Args:
            video_path: Path to video file
            sample_interval_seconds: How often to sample frames for timer detection
            
        Returns:
            List of detected fight segments
        """
        
        self.logger.info(f"🕐 Analyzing video for fight timer: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = int(fps * sample_interval_seconds)
        
        all_detections = []
        frame_number = 0
        
        self.logger.info(f"📊 Video: {total_frames} frames, {fps:.1f} fps")
        self.logger.info(f"🔍 Sampling every {frame_interval} frames ({sample_interval_seconds}s)")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Sample frames at intervals
            if frame_number % frame_interval == 0:
                timestamp_ms = (frame_number / fps) * 1000
                
                timer_detections = self.detect_timer_in_frame(frame, timestamp_ms)
                all_detections.extend(timer_detections)
                
                if len(timer_detections) > 0:
                    self.logger.debug(f"⏱️  Timer detected at {timestamp_ms/1000:.1f}s: "
                                    f"{timer_detections[0].timer_format}")
            
            frame_number += 1
        
        cap.release()
        
        self.logger.info(f"✅ Found {len(all_detections)} timer detections")
        
        # Group detections into fight segments
        fight_segments = self._segment_fight_from_detections(all_detections)
        
        self.logger.info(f"🥋 Identified {len(fight_segments)} fight segments")
        
        return fight_segments
    
    def _segment_fight_from_detections(self, detections: List[TimerDetection]) -> List[FightSegment]:
        """Group timer detections into continuous fight segments"""
        
        if not detections:
            return []
        
        # Sort by timestamp
        detections.sort(key=lambda x: x.timestamp_ms)
        
        segments = []
        current_segment_detections = []
        last_timestamp = None
        
        for detection in detections:
            # Start new segment if gap > 30 seconds or timer reset
            if (last_timestamp is None or 
                detection.timestamp_ms - last_timestamp > 30000 or
                (current_segment_detections and 
                 detection.fight_time_seconds > current_segment_detections[-1].fight_time_seconds)):
                
                # Finalize previous segment
                if current_segment_detections:
                    segment = self._create_fight_segment(current_segment_detections)
                    if segment:
                        segments.append(segment)
                
                # Start new segment
                current_segment_detections = [detection]
            else:
                current_segment_detections.append(detection)
            
            last_timestamp = detection.timestamp_ms
        
        # Finalize last segment
        if current_segment_detections:
            segment = self._create_fight_segment(current_segment_detections)
            if segment:
                segments.append(segment)
        
        return segments
    
    def _create_fight_segment(self, detections: List[TimerDetection]) -> Optional[FightSegment]:
        """Create fight segment from timer detections"""
        
        if len(detections) < 2:  # Need at least 2 detections to define a segment
            return None
        
        start_detection = detections[0]
        end_detection = detections[-1]
        
        # Calculate segment timing
        start_time_ms = start_detection.timestamp_ms
        end_time_ms = end_detection.timestamp_ms
        duration_ms = end_time_ms - start_time_ms
        
        # Estimate fight duration from timer progression
        timer_start = start_detection.fight_time_seconds
        timer_end = end_detection.fight_time_seconds
        fight_duration_seconds = timer_start  # Start time is likely the fight duration
        
        # Calculate confidence based on timer consistency
        confidence = self._calculate_segment_confidence(detections)
        
        # Filter out very short segments (likely false positives)
        if duration_ms < 30000:  # Less than 30 seconds
            return None
        
        return FightSegment(
            start_time_ms=start_time_ms,
            end_time_ms=end_time_ms,
            duration_ms=duration_ms,
            fight_duration_seconds=fight_duration_seconds,
            confidence=confidence,
            timer_detections=detections
        )
    
    def _calculate_segment_confidence(self, detections: List[TimerDetection]) -> float:
        """Calculate confidence for a fight segment based on timer detections"""
        
        if len(detections) < 2:
            return 0.0
        
        # Average detection confidence
        avg_confidence = np.mean([d.confidence for d in detections])
        
        # Timer consistency (should be decreasing)
        timer_values = [d.fight_time_seconds for d in detections]
        decreasing_count = sum(1 for i in range(1, len(timer_values)) 
                              if timer_values[i] <= timer_values[i-1])
        consistency_ratio = decreasing_count / (len(timer_values) - 1)
        
        # Number of detections (more = higher confidence)
        detection_score = min(1.0, len(detections) / 10)
        
        # Combined confidence
        final_confidence = (avg_confidence * 0.4 + 
                          consistency_ratio * 0.4 + 
                          detection_score * 0.2)
        
        return final_confidence
    
    def save_segment_analysis(self, video_path: str, segments: List[FightSegment], 
                            output_path: str) -> None:
        """Save timer detection analysis to JSON file"""
        
        analysis_data = {
            'video_path': str(video_path),
            'analysis_timestamp': datetime.now().isoformat(),
            'total_segments': len(segments),
            'segments': []
        }
        
        for i, segment in enumerate(segments):
            segment_data = {
                'segment_id': i,
                'start_time_ms': segment.start_time_ms,
                'end_time_ms': segment.end_time_ms,
                'duration_ms': segment.duration_ms,
                'duration_human': str(timedelta(milliseconds=segment.duration_ms)),
                'fight_duration_seconds': segment.fight_duration_seconds,
                'fight_duration_human': f"{segment.fight_duration_seconds//60}:{segment.fight_duration_seconds%60:02d}",
                'confidence': segment.confidence,
                'timer_detections_count': len(segment.timer_detections),
                'timer_detections': [
                    {
                        'timestamp_ms': d.timestamp_ms,
                        'fight_time_seconds': d.fight_time_seconds,
                        'timer_format': d.timer_format,
                        'confidence': d.confidence,
                        'text_detected': d.text_detected
                    }
                    for d in segment.timer_detections
                ]
            }
            analysis_data['segments'].append(segment_data)
        
        with open(output_path, 'w') as f:
            json.dump(analysis_data, f, indent=2)
        
        self.logger.info(f"💾 Timer analysis saved: {output_path}")

# Global instance
fight_timer_detector = None

def initialize_fight_timer_detector():
    """Initialize the fight timer detector"""
    global fight_timer_detector
    fight_timer_detector = FightTimerDetector()
    return fight_timer_detector

def get_fight_timer_detector():
    """Get the global fight timer detector"""
    global fight_timer_detector
    if fight_timer_detector is None:
        fight_timer_detector = initialize_fight_timer_detector()
    return fight_timer_detector