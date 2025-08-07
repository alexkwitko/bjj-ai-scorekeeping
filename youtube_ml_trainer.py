#!/usr/bin/env python3
"""
YouTube ML Training System for IBJJF Gesture Recognition
Automatically processes YouTube videos and extracts gestures for training
"""

import cv2
import numpy as np
import os
import json
import time
from datetime import datetime
from pathlib import Path
import sqlite3
import base64
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import yt_dlp
import hashlib

from ibjjf_gesture_detector import ibjjf_detector, IJBJFGesture

@dataclass
class GestureClip:
    """Represents a detected gesture clip for training"""
    id: str
    youtube_url: str
    video_title: str
    gesture: str
    confidence: float
    start_frame: int
    end_frame: int
    timestamp: str
    image_data: str  # Base64 encoded image
    clip_data: Optional[str] = None  # Base64 encoded video clip
    verified: bool = False
    user_label: Optional[str] = None
    notes: str = ""

class YouTubeMLTrainer:
    """Automatic gesture extraction and training from YouTube videos"""
    
    def __init__(self, db_path: str = "gesture_training.db"):
        self.db_path = db_path
        self.clips_dir = Path("gesture_clips")
        self.clips_dir.mkdir(exist_ok=True)
        
        # Initialize database
        self._init_database()
        
        # Training parameters
        self.min_gesture_confidence = 0.7
        self.min_gesture_duration = 0.5  # seconds
        self.max_clip_duration = 3.0     # seconds
        self.frames_per_second = 10      # Process every N frames
        
    def _init_database(self):
        """Initialize SQLite database for gesture clips"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS gesture_clips (
                id TEXT PRIMARY KEY,
                youtube_url TEXT NOT NULL,
                video_title TEXT,
                gesture TEXT NOT NULL,
                confidence REAL,
                start_frame INTEGER,
                end_frame INTEGER,
                timestamp TEXT,
                image_data TEXT,
                clip_data TEXT,
                verified BOOLEAN DEFAULT FALSE,
                user_label TEXT,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_sessions (
                id TEXT PRIMARY KEY,
                youtube_url TEXT NOT NULL,
                video_title TEXT,
                total_clips INTEGER,
                processing_time REAL,
                status TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def process_youtube_video(self, youtube_url: str) -> Dict:
        """Main function to process YouTube video and extract gestures"""
        print(f"🎥 Processing YouTube video: {youtube_url}")
        
        try:
            # Extract video info and download
            video_info = self._get_video_info(youtube_url)
            if not video_info:
                return {'success': False, 'error': 'Failed to get video info'}
            
            print(f"📺 Video: {video_info['title']}")
            print(f"⏱️ Duration: {video_info.get('duration', 'unknown')} seconds")
            
            # Create training session record
            session_id = self._create_training_session(youtube_url, video_info['title'])
            
            # Process video and extract gestures
            clips = self._extract_gestures_from_video(youtube_url, video_info)
            
            # Save clips to database
            saved_clips = []
            for clip in clips:
                if self._save_gesture_clip(clip):
                    saved_clips.append(clip)
            
            # Update session
            self._update_training_session(session_id, len(saved_clips), 'completed')
            
            print(f"✅ Extracted {len(saved_clips)} gesture clips")
            
            return {
                'success': True,
                'session_id': session_id,
                'clips_extracted': len(saved_clips),
                'video_title': video_info['title'],
                'clips': [asdict(clip) for clip in saved_clips]
            }
            
        except Exception as e:
            print(f"❌ Error processing video: {e}")
            return {'success': False, 'error': str(e)}
    
    def _get_video_info(self, youtube_url: str) -> Optional[Dict]:
        """Get YouTube video information"""
        try:
            ydl_opts = {
                'format': 'best[height<=720]',
                'quiet': True,
                'no_warnings': True
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=False)
                
                return {
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'url': info['url'],
                    'thumbnail': info.get('thumbnail', ''),
                    'uploader': info.get('uploader', 'Unknown')
                }
        except Exception as e:
            print(f"Error getting video info: {e}")
            return None
    
    def _extract_gestures_from_video(self, youtube_url: str, video_info: Dict) -> List[GestureClip]:
        """Extract gestures from video stream"""
        print("🔄 Analyzing video for gestures...")
        
        clips = []
        
        try:
            # Open video stream
            cap = cv2.VideoCapture(video_info['url'])
            if not cap.isOpened():
                print("❌ Failed to open video stream")
                return clips
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            print(f"📊 Processing {total_frames} frames at {fps} FPS")
            
            frame_num = 0
            current_gesture_sequence = []
            last_gesture = IJBJFGesture.NO_GESTURE
            gesture_start_frame = 0
            
            # Process every Nth frame for efficiency
            frame_skip = max(1, int(fps / self.frames_per_second))
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames for processing efficiency
                if frame_num % frame_skip != 0:
                    frame_num += 1
                    continue
                
                # Detect gesture in current frame
                result = ibjjf_detector.detect_gesture(frame)
                current_gesture = result['gesture_enum']
                confidence = result['confidence']
                
                # Track gesture sequences
                if current_gesture != IJBJFGesture.NO_GESTURE and confidence >= self.min_gesture_confidence:
                    
                    if current_gesture != last_gesture:
                        # New gesture started
                        if last_gesture != IJBJFGesture.NO_GESTURE:
                            # Save previous gesture if it was long enough
                            self._save_gesture_sequence(clips, current_gesture_sequence, 
                                                      youtube_url, video_info, 
                                                      gesture_start_frame, frame_num, fps)
                        
                        # Start new sequence
                        current_gesture_sequence = [(frame_num, frame, current_gesture, confidence)]
                        gesture_start_frame = frame_num
                        last_gesture = current_gesture
                    else:
                        # Continue current gesture
                        current_gesture_sequence.append((frame_num, frame, current_gesture, confidence))
                
                else:
                    # No gesture or low confidence
                    if last_gesture != IJBJFGesture.NO_GESTURE and len(current_gesture_sequence) > 0:
                        # End of gesture sequence
                        self._save_gesture_sequence(clips, current_gesture_sequence,
                                                  youtube_url, video_info,
                                                  gesture_start_frame, frame_num, fps)
                        current_gesture_sequence = []
                        last_gesture = IJBJFGesture.NO_GESTURE
                
                frame_num += 1
                
                # Progress update
                if frame_num % (frame_skip * 100) == 0:
                    progress = (frame_num / total_frames) * 100
                    print(f"📈 Progress: {progress:.1f}% - Found {len(clips)} gestures")
            
            # Handle any remaining sequence
            if len(current_gesture_sequence) > 0:
                self._save_gesture_sequence(clips, current_gesture_sequence,
                                          youtube_url, video_info,
                                          gesture_start_frame, frame_num, fps)
            
            cap.release()
            
        except Exception as e:
            print(f"Error extracting gestures: {e}")
        
        return clips
    
    def _save_gesture_sequence(self, clips: List[GestureClip], sequence: List, 
                              youtube_url: str, video_info: Dict,
                              start_frame: int, end_frame: int, fps: float):
        """Save a detected gesture sequence as a clip"""
        
        if len(sequence) == 0:
            return
        
        # Calculate duration
        duration = (end_frame - start_frame) / fps
        
        # Only save if duration meets minimum requirements
        if duration < self.min_gesture_duration or duration > self.max_clip_duration:
            return
        
        # Get best frame (highest confidence)
        best_frame_data = max(sequence, key=lambda x: x[3])
        _, best_frame, gesture, confidence = best_frame_data
        
        # Create clip ID
        clip_id = hashlib.md5(f"{youtube_url}_{start_frame}_{end_frame}".encode()).hexdigest()[:12]
        
        # Encode frame as image
        _, buffer = cv2.imencode('.jpg', best_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Create clip object
        clip = GestureClip(
            id=clip_id,
            youtube_url=youtube_url,
            video_title=video_info['title'],
            gesture=gesture.value,
            confidence=confidence,
            start_frame=start_frame,
            end_frame=end_frame,
            timestamp=f"{start_frame/fps:.1f}s - {end_frame/fps:.1f}s",
            image_data=image_base64,
            notes=f"Auto-detected with {confidence:.2f} confidence"
        )
        
        clips.append(clip)
        print(f"📎 Extracted: {gesture.value} ({confidence:.2f}) at {clip.timestamp}")
    
    def _create_training_session(self, youtube_url: str, video_title: str) -> str:
        """Create training session record"""
        session_id = hashlib.md5(f"{youtube_url}_{time.time()}".encode()).hexdigest()[:12]
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO training_sessions (id, youtube_url, video_title, total_clips, status)
            VALUES (?, ?, ?, 0, 'processing')
        ''', (session_id, youtube_url, video_title))
        
        conn.commit()
        conn.close()
        
        return session_id
    
    def _update_training_session(self, session_id: str, clips_count: int, status: str):
        """Update training session with results"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE training_sessions 
            SET total_clips = ?, status = ?
            WHERE id = ?
        ''', (clips_count, status, session_id))
        
        conn.commit()
        conn.close()
    
    def _save_gesture_clip(self, clip: GestureClip) -> bool:
        """Save gesture clip to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO gesture_clips 
                (id, youtube_url, video_title, gesture, confidence, start_frame, 
                 end_frame, timestamp, image_data, clip_data, verified, user_label, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                clip.id, clip.youtube_url, clip.video_title, clip.gesture,
                clip.confidence, clip.start_frame, clip.end_frame, clip.timestamp,
                clip.image_data, clip.clip_data, clip.verified, clip.user_label, clip.notes
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"Error saving clip: {e}")
            return False
    
    def get_all_clips(self, limit: int = 100) -> List[Dict]:
        """Get all extracted gesture clips"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM gesture_clips 
            ORDER BY created_at DESC 
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        # Convert to dictionaries
        columns = ['id', 'youtube_url', 'video_title', 'gesture', 'confidence',
                  'start_frame', 'end_frame', 'timestamp', 'image_data', 'clip_data',
                  'verified', 'user_label', 'notes', 'created_at']
        
        clips = []
        for row in rows:
            clip_dict = dict(zip(columns, row))
            clips.append(clip_dict)
        
        return clips
    
    def update_clip_label(self, clip_id: str, new_label: str, notes: str = "") -> bool:
        """Update gesture clip label and mark as verified"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE gesture_clips 
                SET user_label = ?, verified = TRUE, notes = ?
                WHERE id = ?
            ''', (new_label, notes, clip_id))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"Error updating clip label: {e}")
            return False
    
    def get_training_sessions(self) -> List[Dict]:
        """Get all training sessions"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM training_sessions 
            ORDER BY created_at DESC
        ''')
        
        rows = cursor.fetchall()
        conn.close()
        
        columns = ['id', 'youtube_url', 'video_title', 'total_clips', 
                  'processing_time', 'status', 'created_at']
        
        sessions = []
        for row in rows:
            session_dict = dict(zip(columns, row))
            sessions.append(session_dict)
        
        return sessions

# Global trainer instance
youtube_trainer = YouTubeMLTrainer()