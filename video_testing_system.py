"""
Video Testing System for BJJ AI Scorekeeping
Allows uploading and testing videos to validate gesture recognition
Perfect for testing with competition footage before live tournaments
"""

import os
import cv2
import json
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import sqlite3
import hashlib
import time

# Video processing
import moviepy.editor as mp

# Our systems
from hybrid_gesture_system import get_hybrid_gesture_system, GestureType
from manual_control_fallback import get_manual_fallback

class TestVideoProcessor:
    """
    Processes test videos frame by frame and logs gesture recognition results
    """
    
    def __init__(self, test_data_dir: str = "video_testing_data"):
        self.test_data_dir = Path(test_data_dir)
        self.test_data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.uploads_dir = self.test_data_dir / "uploads"
        self.results_dir = self.test_data_dir / "results"
        self.frames_dir = self.test_data_dir / "frames"
        
        for dir in [self.uploads_dir, self.results_dir, self.frames_dir]:
            dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize database for test results
        self.init_test_database()
        
        # Get our gesture systems
        self.hybrid_system = get_hybrid_gesture_system()
        self.manual_fallback = get_manual_fallback()
        
    def init_test_database(self):
        """Initialize SQLite database for test results"""
        db_path = self.test_data_dir / "test_results.db"
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        
        # Test sessions table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS test_sessions (
                session_id TEXT PRIMARY KEY,
                video_name TEXT,
                video_path TEXT,
                start_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                end_time DATETIME,
                total_frames INTEGER,
                frames_processed INTEGER,
                gestures_detected INTEGER,
                scoring_gestures INTEGER,
                control_gestures INTEGER,
                avg_processing_time_ms REAL,
                notes TEXT
            )
        """)
        
        # Frame results table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS frame_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                frame_number INTEGER,
                timestamp_ms INTEGER,
                gesture_type TEXT,
                gesture_detected TEXT,
                confidence REAL,
                processing_time_ms REAL,
                finger_count INTEGER,
                referee_arm TEXT,
                control_gesture TEXT,
                frame_saved BOOLEAN DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES test_sessions (session_id)
            )
        """)
        
        # Manual annotations table (for comparison)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS manual_annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                timestamp_ms INTEGER,
                actual_gesture TEXT,
                annotator TEXT,
                notes TEXT,
                FOREIGN KEY (session_id) REFERENCES test_sessions (session_id)
            )
        """)
        
        self.conn.commit()
    
    def process_test_video(self, video_path: str, 
                          save_interesting_frames: bool = True,
                          frame_skip: int = 1) -> str:
        """
        Process uploaded test video frame by frame
        
        Args:
            video_path: Path to uploaded video
            save_interesting_frames: Whether to save frames with gestures
            frame_skip: Process every Nth frame (1 = every frame)
            
        Returns:
            session_id: Unique ID for this test session
        """
        
        session_id = f"test_{int(time.time())}_{hashlib.md5(video_path.encode()).hexdigest()[:8]}"
        video_name = Path(video_path).name
        
        self.logger.info(f"🎬 Starting video test session: {session_id}")
        self.logger.info(f"📁 Video: {video_name}")
        
        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise Exception(f"Could not open video: {video_path}")
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_ms = (total_frames / fps) * 1000
            
            self.logger.info(f"📊 Video properties: {total_frames} frames, {fps:.1f} fps, {duration_ms/1000:.1f}s duration")
            
            # Create test session record
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO test_sessions (
                    session_id, video_name, video_path, total_frames
                ) VALUES (?, ?, ?, ?)
            """, (session_id, video_name, video_path, total_frames))
            self.conn.commit()
            
            # Process frames
            frame_number = 0
            frames_processed = 0
            gestures_detected = 0
            scoring_gestures = 0
            control_gestures = 0
            processing_times = []
            
            self.logger.info("🔄 Processing frames...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_number += 1
                
                # Skip frames if requested
                if frame_number % frame_skip != 0:
                    continue
                
                timestamp_ms = (frame_number / fps) * 1000
                
                # Process frame through hybrid system
                start_time = time.time()
                
                if self.hybrid_system:
                    try:
                        hybrid_result = self.hybrid_system.process_frame(frame)
                        processing_time_ms = (time.time() - start_time) * 1000
                        processing_times.append(processing_time_ms)
                        
                        # Extract results
                        gesture_type = hybrid_result.gesture_type.value
                        overall_confidence = hybrid_result.overall_confidence
                        
                        # Scoring gesture data
                        finger_count = None
                        referee_arm = None
                        if hybrid_result.scoring_gesture:
                            finger_count = hybrid_result.scoring_gesture.finger_count
                            referee_arm = hybrid_result.scoring_gesture.referee_arm
                            scoring_gestures += 1
                        
                        # Control gesture data
                        control_gesture = None
                        if hybrid_result.control_gesture:
                            control_gesture = hybrid_result.control_gesture.value
                            control_gestures += 1
                        
                        # Check if this is an interesting frame
                        is_interesting = (
                            gesture_type != "no_gesture" or
                            overall_confidence > 0.5 or
                            hybrid_result.scoring_gesture is not None or
                            hybrid_result.control_gesture is not None
                        )
                        
                        if is_interesting:
                            gestures_detected += 1
                            
                            # Save frame if requested
                            frame_saved = False
                            if save_interesting_frames:
                                frame_filename = f"{session_id}_frame_{frame_number:06d}_{gesture_type}.jpg"
                                frame_path = self.frames_dir / frame_filename
                                cv2.imwrite(str(frame_path), frame)
                                frame_saved = True
                        
                        # Save to database
                        cursor.execute("""
                            INSERT INTO frame_results (
                                session_id, frame_number, timestamp_ms, gesture_type,
                                gesture_detected, confidence, processing_time_ms,
                                finger_count, referee_arm, control_gesture, frame_saved
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            session_id, frame_number, timestamp_ms, gesture_type,
                            control_gesture or f"{finger_count}_fingers" if finger_count else "no_gesture",
                            overall_confidence, processing_time_ms, finger_count,
                            referee_arm, control_gesture, frame_saved
                        ))
                        
                        frames_processed += 1
                        
                        # Progress logging every 100 frames
                        if frames_processed % 100 == 0:
                            progress = (frame_number / total_frames) * 100
                            self.logger.info(f"📈 Progress: {progress:.1f}% - {gestures_detected} gestures detected")
                        
                    except Exception as e:
                        self.logger.error(f"Error processing frame {frame_number}: {e}")
                        continue
                else:
                    self.logger.warning("Hybrid system not available")
                    break
            
            cap.release()
            
            # Update session with final results
            avg_processing_time = np.mean(processing_times) if processing_times else 0
            
            cursor.execute("""
                UPDATE test_sessions SET
                    end_time = CURRENT_TIMESTAMP,
                    frames_processed = ?,
                    gestures_detected = ?,
                    scoring_gestures = ?,
                    control_gestures = ?,
                    avg_processing_time_ms = ?
                WHERE session_id = ?
            """, (
                frames_processed, gestures_detected, scoring_gestures, 
                control_gestures, avg_processing_time, session_id
            ))
            self.conn.commit()
            
            self.logger.info("✅ Video processing complete!")
            self.logger.info(f"📊 Results Summary:")
            self.logger.info(f"   - Frames processed: {frames_processed}/{total_frames}")
            self.logger.info(f"   - Gestures detected: {gestures_detected}")
            self.logger.info(f"   - Scoring gestures: {scoring_gestures}")
            self.logger.info(f"   - Control gestures: {control_gestures}")
            self.logger.info(f"   - Avg processing time: {avg_processing_time:.1f}ms")
            
            # Generate detailed report
            self.generate_test_report(session_id)
            
            return session_id
            
        except Exception as e:
            self.logger.error(f"Video processing failed: {e}")
            # Mark session as failed
            cursor = self.conn.cursor()
            cursor.execute("""
                UPDATE test_sessions SET 
                    end_time = CURRENT_TIMESTAMP,
                    notes = ?
                WHERE session_id = ?
            """, (f"Failed: {str(e)}", session_id))
            self.conn.commit()
            raise
    
    def generate_test_report(self, session_id: str) -> Dict[str, Any]:
        """Generate comprehensive test report"""
        cursor = self.conn.cursor()
        
        # Get session info
        session = cursor.execute(
            "SELECT * FROM test_sessions WHERE session_id = ?", 
            (session_id,)
        ).fetchone()
        
        if not session:
            return {'error': 'Session not found'}
        
        # Get frame results
        frames = cursor.execute("""
            SELECT * FROM frame_results 
            WHERE session_id = ? 
            ORDER BY frame_number
        """, (session_id,)).fetchall()
        
        # Calculate statistics
        total_frames = session[4]  # total_frames column
        frames_processed = session[5]  # frames_processed column
        gestures_detected = session[6]  # gestures_detected column
        
        # Gesture type distribution
        gesture_distribution = {}
        confidence_scores = []
        processing_times = []
        
        for frame in frames:
            gesture_type = frame[3]  # gesture_type column
            confidence = frame[5]    # confidence column
            proc_time = frame[6]     # processing_time_ms column
            
            if gesture_type != 'no_gesture':
                gesture_distribution[gesture_type] = gesture_distribution.get(gesture_type, 0) + 1
            
            if confidence > 0:
                confidence_scores.append(confidence)
            
            if proc_time > 0:
                processing_times.append(proc_time)
        
        # Performance metrics
        detection_rate = (gestures_detected / frames_processed) * 100 if frames_processed > 0 else 0
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
        avg_processing_time = np.mean(processing_times) if processing_times else 0
        fps_estimate = 1000 / avg_processing_time if avg_processing_time > 0 else 0
        
        report = {
            'session_id': session_id,
            'video_name': session[1],
            'timestamp': session[3],
            'performance': {
                'total_frames': total_frames,
                'frames_processed': frames_processed,
                'processing_coverage': (frames_processed / total_frames) * 100 if total_frames > 0 else 0,
                'gestures_detected': gestures_detected,
                'detection_rate_percent': detection_rate,
                'avg_confidence': avg_confidence,
                'avg_processing_time_ms': avg_processing_time,
                'estimated_fps': fps_estimate
            },
            'gesture_distribution': gesture_distribution,
            'quality_metrics': {
                'high_confidence_detections': len([c for c in confidence_scores if c > 0.8]),
                'medium_confidence_detections': len([c for c in confidence_scores if 0.5 < c <= 0.8]),
                'low_confidence_detections': len([c for c in confidence_scores if 0 < c <= 0.5])
            }
        }
        
        # Save report to file
        report_path = self.results_dir / f"{session_id}_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"📄 Test report saved: {report_path}")
        
        return report
    
    def add_manual_annotation(self, session_id: str, timestamp_ms: int, 
                            actual_gesture: str, annotator: str = "manual", 
                            notes: str = "") -> bool:
        """Add manual annotation for comparison with AI detection"""
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO manual_annotations (
                    session_id, timestamp_ms, actual_gesture, annotator, notes
                ) VALUES (?, ?, ?, ?, ?)
            """, (session_id, timestamp_ms, actual_gesture, annotator, notes))
            self.conn.commit()
            return True
        except Exception as e:
            self.logger.error(f"Failed to add manual annotation: {e}")
            return False
    
    def compare_with_manual_annotations(self, session_id: str) -> Dict[str, Any]:
        """Compare AI detections with manual annotations"""
        cursor = self.conn.cursor()
        
        # Get manual annotations
        annotations = cursor.execute("""
            SELECT timestamp_ms, actual_gesture FROM manual_annotations 
            WHERE session_id = ? ORDER BY timestamp_ms
        """, (session_id,)).fetchall()
        
        if not annotations:
            return {'error': 'No manual annotations found'}
        
        # Get AI detections
        detections = cursor.execute("""
            SELECT timestamp_ms, gesture_detected, confidence FROM frame_results 
            WHERE session_id = ? AND gesture_detected != 'no_gesture'
            ORDER BY timestamp_ms
        """, (session_id,)).fetchall()
        
        # Compare annotations with detections (within time windows)
        comparisons = []
        tolerance_ms = 2000  # 2 second tolerance
        
        for ann_time, actual_gesture in annotations:
            # Find closest AI detection within tolerance
            closest_detection = None
            min_time_diff = float('inf')
            
            for det_time, detected_gesture, confidence in detections:
                time_diff = abs(det_time - ann_time)
                if time_diff <= tolerance_ms and time_diff < min_time_diff:
                    min_time_diff = time_diff
                    closest_detection = (detected_gesture, confidence, time_diff)
            
            comparisons.append({
                'timestamp_ms': ann_time,
                'actual_gesture': actual_gesture,
                'detected_gesture': closest_detection[0] if closest_detection else None,
                'detection_confidence': closest_detection[1] if closest_detection else 0,
                'time_difference_ms': closest_detection[2] if closest_detection else None,
                'correct': closest_detection[0] == actual_gesture if closest_detection else False
            })
        
        # Calculate accuracy metrics
        correct_detections = len([c for c in comparisons if c['correct']])
        total_annotations = len(comparisons)
        accuracy = (correct_detections / total_annotations) * 100 if total_annotations > 0 else 0
        
        return {
            'session_id': session_id,
            'total_annotations': total_annotations,
            'correct_detections': correct_detections,
            'accuracy_percent': accuracy,
            'comparisons': comparisons
        }
    
    def get_test_sessions(self) -> List[Dict[str, Any]]:
        """Get list of all test sessions"""
        cursor = self.conn.cursor()
        sessions = cursor.execute("""
            SELECT session_id, video_name, start_time, frames_processed, 
                   gestures_detected, avg_processing_time_ms
            FROM test_sessions 
            ORDER BY start_time DESC
        """).fetchall()
        
        return [
            {
                'session_id': s[0],
                'video_name': s[1],
                'start_time': s[2],
                'frames_processed': s[3],
                'gestures_detected': s[4],
                'avg_processing_time_ms': s[5]
            }
            for s in sessions
        ]

# Global instance
test_video_processor = None

def initialize_test_video_processor():
    """Initialize the test video processor"""
    global test_video_processor
    test_video_processor = TestVideoProcessor()
    return test_video_processor

def get_test_video_processor():
    """Get the global test video processor"""
    global test_video_processor
    if test_video_processor is None:
        test_video_processor = initialize_test_video_processor()
    return test_video_processor