#!/usr/bin/env python3

import cv2
import numpy as np
import json
import os
import re
from datetime import datetime, timedelta
import pytesseract
from PIL import Image
import yt_dlp
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IBJJFVideoAnalyzer:
    def __init__(self):
        self.output_dir = Path("training_data/ibjjf_analysis")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # OCR configuration for score/timer detection
        self.ocr_config = '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789:'
        
        # Score regions (typical positions in IBJJF videos)
        self.score_regions = {
            'red_score': {'x': 0.1, 'y': 0.1, 'w': 0.15, 'h': 0.08},  # Top left
            'blue_score': {'x': 0.75, 'y': 0.1, 'w': 0.15, 'h': 0.08},  # Top right
            'timer': {'x': 0.4, 'y': 0.05, 'w': 0.2, 'h': 0.06},  # Top center
            'advantage_red': {'x': 0.05, 'y': 0.2, 'w': 0.1, 'h': 0.05},  # Below red score
            'advantage_blue': {'x': 0.85, 'y': 0.2, 'w': 0.1, 'h': 0.05},  # Below blue score
        }
        
        # Movement patterns to detect
        self.movement_patterns = {
            'point_award': 'referee raises arm with fingers',
            'advantage_award': 'referee raises one finger',
            'penalty': 'referee makes penalty gesture',
            'match_start': 'referee signals start',
            'match_end': 'referee signals end',
            'pause': 'referee signals pause'
        }
        
        self.analysis_data = {
            'video_info': {},
            'score_changes': [],
            'referee_movements': [],
            'correlations': [],
            'training_samples': []
        }
    
    def download_ibjjf_video(self, url):
        """Download IBJJF video for analysis"""
        try:
            ydl_opts = {
                'format': 'best[height<=720]',  # 720p max for processing
                'outtmpl': str(self.output_dir / '%(title)s.%(ext)s'),
                'quiet': True
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                video_path = ydl.prepare_filename(info)
                
            logger.info(f"Downloaded: {video_path}")
            return video_path, info
            
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return None, None
    
    def extract_score_region(self, frame, region_name):
        """Extract score/timer region from frame"""
        try:
            region = self.score_regions[region_name]
            h, w = frame.shape[:2]
            
            x1 = int(region['x'] * w)
            y1 = int(region['y'] * h)
            x2 = int((region['x'] + region['w']) * w)
            y2 = int((region['y'] + region['h']) * h)
            
            # Extract region
            score_region = frame[y1:y2, x1:x2]
            
            # Preprocess for OCR
            gray = cv2.cvtColor(score_region, cv2.COLOR_BGR2GRAY)
            # Apply threshold to make text more readable
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            return thresh, (x1, y1, x2, y2)
            
        except Exception as e:
            logger.error(f"Error extracting {region_name}: {e}")
            return None, None
    
    def ocr_score(self, image):
        """Extract score/timer using OCR"""
        try:
            # Use pytesseract to read text
            text = pytesseract.image_to_string(image, config=self.ocr_config)
            text = text.strip()
            
            # Parse different formats
            if ':' in text:  # Timer format (MM:SS)
                return self.parse_timer(text)
            elif text.isdigit():  # Score format
                return int(text)
            else:
                return None
                
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return None
    
    def parse_timer(self, timer_text):
        """Parse timer text to seconds"""
        try:
            # Remove any non-digit/colon characters
            timer_text = re.sub(r'[^0-9:]', '', timer_text)
            
            if ':' in timer_text:
                parts = timer_text.split(':')
                if len(parts) == 2:
                    minutes = int(parts[0])
                    seconds = int(parts[1])
                    return minutes * 60 + seconds
                elif len(parts) == 3:
                    hours = int(parts[0])
                    minutes = int(parts[1])
                    seconds = int(parts[2])
                    return hours * 3600 + minutes * 60 + seconds
            
            return None
            
        except Exception as e:
            logger.error(f"Timer parsing error: {e}")
            return None
    
    def detect_referee_movement(self, frame, prev_frame=None):
        """Detect referee movement patterns"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                
                # Calculate optical flow
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                
                # Analyze movement patterns
                movement_info = self.analyze_movement_pattern(flow, frame)
                return movement_info
            
            return None
            
        except Exception as e:
            logger.error(f"Movement detection error: {e}")
            return None
    
    def analyze_movement_pattern(self, flow, frame):
        """Analyze optical flow for referee movement patterns"""
        try:
            h, w = flow.shape[:2]
            
            # Focus on center region (where referee typically is)
            center_x, center_y = w // 2, h // 2
            center_region = flow[center_y-50:center_y+50, center_x-50:center_x+50]
            
            if center_region.size == 0:
                return None
            
            # Calculate movement magnitude and direction
            magnitude, angle = cv2.cartToPolar(center_region[..., 0], center_region[..., 1])
            
            avg_magnitude = np.mean(magnitude)
            avg_angle = np.mean(angle)
            
            # Classify movement type
            movement_type = self.classify_movement(avg_magnitude, avg_angle, frame)
            
            return {
                'type': movement_type,
                'magnitude': float(avg_magnitude),
                'angle': float(avg_angle),
                'confidence': min(avg_magnitude / 10.0, 1.0)  # Normalize confidence
            }
            
        except Exception as e:
            logger.error(f"Movement analysis error: {e}")
            return None
    
    def classify_movement(self, magnitude, angle, frame):
        """Classify referee movement based on magnitude and angle"""
        try:
            # Convert angle to degrees
            angle_deg = np.degrees(angle)
            
            # Define movement thresholds
            if magnitude < 2.0:
                return 'minimal_movement'
            elif magnitude < 5.0:
                if 45 <= angle_deg <= 135:  # Upward movement
                    return 'arm_raise'
                elif 225 <= angle_deg <= 315:  # Downward movement
                    return 'arm_lower'
                else:
                    return 'side_movement'
            else:
                if 45 <= angle_deg <= 135:
                    return 'strong_arm_raise'
                elif 225 <= angle_deg <= 315:
                    return 'strong_arm_lower'
                else:
                    return 'strong_side_movement'
                    
        except Exception as e:
            logger.error(f"Movement classification error: {e}")
            return 'unknown'
    
    def analyze_video(self, video_path, sample_rate=1):
        """Analyze IBJJF video for score changes and referee movements"""
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps
            
            logger.info(f"Analyzing video: {duration:.1f}s, {total_frames} frames, {fps} fps")
            
            frame_count = 0
            prev_frame = None
            prev_scores = {'red': None, 'blue': None, 'timer': None}
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Sample frames based on rate
                if frame_count % sample_rate != 0:
                    frame_count += 1
                    continue
                
                current_time = frame_count / fps
                
                # Extract scores and timer
                current_scores = {}
                for region_name in ['red_score', 'blue_score', 'timer']:
                    score_img, coords = self.extract_score_region(frame, region_name)
                    if score_img is not None:
                        score_value = self.ocr_score(score_img)
                        current_scores[region_name.replace('_score', '')] = score_value
                
                # Detect score changes
                score_changes = self.detect_score_changes(prev_scores, current_scores, current_time)
                if score_changes:
                    self.analysis_data['score_changes'].extend(score_changes)
                
                # Detect referee movements
                movement = self.detect_referee_movement(frame, prev_frame)
                if movement:
                    movement['timestamp'] = current_time
                    self.analysis_data['referee_movements'].append(movement)
                
                # Create training samples when score changes occur
                if score_changes and movement:
                    training_sample = self.create_training_sample(
                        score_changes, movement, frame, current_time
                    )
                    if training_sample:
                        self.analysis_data['training_samples'].append(training_sample)
                
                prev_frame = frame.copy()
                prev_scores = current_scores.copy()
                frame_count += 1
                
                # Progress update
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"Progress: {progress:.1f}%")
            
            cap.release()
            
            # Analyze correlations
            self.analyze_correlations()
            
            # Save analysis results
            self.save_analysis_results(video_path)
            
            logger.info(f"Analysis complete. Found {len(self.analysis_data['score_changes'])} score changes, "
                       f"{len(self.analysis_data['referee_movements'])} movements, "
                       f"{len(self.analysis_data['training_samples'])} training samples")
            
            return self.analysis_data
            
        except Exception as e:
            logger.error(f"Video analysis error: {e}")
            return None
    
    def detect_score_changes(self, prev_scores, current_scores, timestamp):
        """Detect when scores change"""
        changes = []
        
        for score_type in ['red', 'blue', 'timer']:
            prev = prev_scores.get(score_type)
            current = current_scores.get(score_type)
            
            if prev is not None and current is not None and prev != current:
                changes.append({
                    'type': score_type,
                    'previous': prev,
                    'current': current,
                    'timestamp': timestamp,
                    'change': current - prev if isinstance(current, (int, float)) else None
                })
        
        return changes
    
    def create_training_sample(self, score_changes, movement, frame, timestamp):
        """Create training sample from score change and movement"""
        try:
            # Extract frame features
            frame_features = self.extract_frame_features(frame)
            
            # Determine what type of scoring occurred
            score_type = self.determine_score_type(score_changes)
            
            sample = {
                'timestamp': timestamp,
                'movement_type': movement['type'],
                'movement_magnitude': movement['magnitude'],
                'movement_angle': movement['angle'],
                'movement_confidence': movement['confidence'],
                'score_changes': score_changes,
                'score_type': score_type,
                'frame_features': frame_features
            }
            
            return sample
            
        except Exception as e:
            logger.error(f"Training sample creation error: {e}")
            return None
    
    def extract_frame_features(self, frame):
        """Extract relevant features from frame"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize for consistent feature extraction
            resized = cv2.resize(gray, (224, 224))
            
            # Extract basic features
            features = {
                'mean_intensity': float(np.mean(resized)),
                'std_intensity': float(np.std(resized)),
                'histogram': resized.flatten().tolist()[:100]  # First 100 values
            }
            
            return features
            
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return {}
    
    def determine_score_type(self, score_changes):
        """Determine what type of scoring occurred"""
        try:
            for change in score_changes:
                if change['type'] == 'red' or change['type'] == 'blue':
                    if change['change'] == 1:
                        return 'advantage'
                    elif change['change'] in [2, 3, 4]:
                        return 'points'
                    elif change['change'] < 0:
                        return 'penalty'
                elif change['type'] == 'timer':
                    if change['current'] == 0:
                        return 'match_end'
            
            return 'unknown'
            
        except Exception as e:
            logger.error(f"Score type determination error: {e}")
            return 'unknown'
    
    def analyze_correlations(self):
        """Analyze correlations between movements and score changes"""
        try:
            correlations = []
            
            for movement in self.analysis_data['referee_movements']:
                # Find score changes within 2 seconds of movement
                movement_time = movement['timestamp']
                related_changes = []
                
                for change in self.analysis_data['score_changes']:
                    time_diff = abs(change['timestamp'] - movement_time)
                    if time_diff <= 2.0:  # Within 2 seconds
                        related_changes.append(change)
                
                if related_changes:
                    correlation = {
                        'movement': movement,
                        'related_changes': related_changes,
                        'time_difference': [abs(c['timestamp'] - movement_time) for c in related_changes],
                        'correlation_strength': len(related_changes) / 1.0  # Simple metric
                    }
                    correlations.append(correlation)
            
            self.analysis_data['correlations'] = correlations
            
            logger.info(f"Found {len(correlations)} movement-score correlations")
            
        except Exception as e:
            logger.error(f"Correlation analysis error: {e}")
    
    def save_analysis_results(self, video_path):
        """Save analysis results to file"""
        try:
            video_name = Path(video_path).stem
            output_file = self.output_dir / f"{video_name}_analysis.json"
            
            # Convert numpy types to native Python types for JSON serialization
            serializable_data = self.make_json_serializable(self.analysis_data)
            
            with open(output_file, 'w') as f:
                json.dump(serializable_data, f, indent=2)
            
            logger.info(f"Analysis results saved to {output_file}")
            
        except Exception as e:
            logger.error(f"Error saving analysis results: {e}")
    
    def make_json_serializable(self, obj):
        """Convert numpy types to JSON serializable types"""
        if isinstance(obj, dict):
            return {k: self.make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    def generate_training_data(self):
        """Generate training data from analysis results"""
        try:
            training_data = []
            
            for sample in self.analysis_data['training_samples']:
                # Create feature vector
                features = [
                    sample['movement_magnitude'],
                    sample['movement_angle'],
                    sample['movement_confidence'],
                    sample['frame_features']['mean_intensity'],
                    sample['frame_features']['std_intensity']
                ]
                
                # Create label
                label = self.encode_score_type(sample['score_type'])
                
                training_data.append({
                    'features': features,
                    'label': label,
                    'score_type': sample['score_type'],
                    'timestamp': sample['timestamp']
                })
            
            # Save training data
            training_file = self.output_dir / "training_data.json"
            with open(training_file, 'w') as f:
                json.dump(training_data, f, indent=2)
            
            logger.info(f"Generated {len(training_data)} training samples")
            return training_data
            
        except Exception as e:
            logger.error(f"Training data generation error: {e}")
            return None
    
    def encode_score_type(self, score_type):
        """Encode score type as numerical label"""
        encoding = {
            'advantage': 0,
            'points': 1,
            'penalty': 2,
            'match_end': 3,
            'unknown': 4
        }
        return encoding.get(score_type, 4)

# Example usage
if __name__ == "__main__":
    analyzer = IBJJFVideoAnalyzer()
    
    # Example IBJJF video URL
    video_url = "https://www.youtube.com/watch?v=example"
    
    # Download and analyze
    video_path, info = analyzer.download_ibjjf_video(video_url)
    if video_path:
        results = analyzer.analyze_video(video_path, sample_rate=5)  # Sample every 5th frame
        if results:
            training_data = analyzer.generate_training_data()
            print(f"Analysis complete! Generated {len(training_data)} training samples.") 