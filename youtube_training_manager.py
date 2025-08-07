"""
YouTube Training Data Manager
Automatically downloads, processes, and manages training data from YouTube videos
Keeps registry of processed videos and training results
"""

import os
import json
import sqlite3
import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import cv2
import numpy as np

# YouTube downloading
import yt_dlp
from urllib.parse import urlparse, parse_qs

# Video processing - updated for new moviepy API
try:
    import moviepy
    from moviepy import VideoFileClip
    # AudioFileClip not needed for video-only clips
except ImportError:
    moviepy = None
    VideoFileClip = None

# ML training data
from control_gesture_classifier import ControlGesture

# Automatic video cutting and labeling
from automatic_video_cutter import get_automatic_video_cutter
from automatic_gesture_labeler import get_automatic_gesture_labeler

class ProcessingStatus(Enum):
    """Status of video processing"""
    PENDING = "pending"
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    PROCESSING = "processing"
    CLIPS_EXTRACTED = "clips_extracted"
    LABELING_REQUIRED = "labeling_required"
    PARTIALLY_LABELED = "partially_labeled"
    FULLY_LABELED = "fully_labeled"
    TRAINING_DATA_CREATED = "training_data_created"
    FAILED = "failed"

class LabelingStatus(Enum):
    """Status of clip labeling"""
    UNLABELED = "unlabeled"
    IN_PROGRESS = "in_progress"
    LABELED = "labeled"
    VERIFIED = "verified"
    REJECTED = "rejected"

@dataclass
class VideoRecord:
    """Record of a YouTube video in our system"""
    video_id: str
    url: str
    title: str
    duration_seconds: int
    upload_date: str
    channel_name: str
    description: str
    added_date: datetime
    status: ProcessingStatus
    download_path: Optional[str] = None
    clips_count: int = 0
    labeled_clips: int = 0
    training_samples_generated: int = 0
    last_processed: Optional[datetime] = None
    processing_notes: str = ""

@dataclass
class VideoClip:
    """Individual clip extracted from video"""
    clip_id: str
    video_id: str
    start_time: float
    end_time: float
    duration: float
    clip_path: str
    thumbnail_path: str
    status: LabelingStatus
    gesture_label: Optional[str] = None
    confidence: float = 0.0
    labeled_by: Optional[str] = None
    labeled_date: Optional[datetime] = None
    verification_count: int = 0
    notes: str = ""

@dataclass
class TrainingSession:
    """Record of a training session"""
    session_id: str
    start_time: datetime
    end_time: Optional[datetime]
    videos_used: List[str]
    clips_used: int
    samples_generated: int
    model_accuracy: float
    notes: str
    model_path: str

class YouTubeTrainingManager:
    """
    Manages YouTube video processing pipeline for ML training
    """
    
    def __init__(self, data_dir: str = "youtube_training_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.videos_dir = self.data_dir / "videos"
        self.clips_dir = self.data_dir / "clips"
        self.thumbnails_dir = self.data_dir / "thumbnails"
        self.training_data_dir = self.data_dir / "training_data"
        
        for dir in [self.videos_dir, self.clips_dir, self.thumbnails_dir, self.training_data_dir]:
            dir.mkdir(exist_ok=True)
            
        self.logger = logging.getLogger(__name__)
        
        # Initialize database
        self.init_database()
        
        # YouTube downloader settings
        self.ydl_opts = {
            'format': 'best[height<=720]',  # Max 720p for processing efficiency
            'outtmpl': str(self.videos_dir / '%(id)s.%(ext)s'),
            'writeinfojson': True,
            'writethumbnail': True,
        }
        
    def init_database(self):
        """Initialize SQLite database for tracking videos and clips"""
        db_path = self.data_dir / "training_registry.db"
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        
        # Videos table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                url TEXT UNIQUE NOT NULL,
                title TEXT,
                duration_seconds INTEGER,
                upload_date TEXT,
                channel_name TEXT,
                description TEXT,
                added_date DATETIME DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'pending',
                download_path TEXT,
                clips_count INTEGER DEFAULT 0,
                labeled_clips INTEGER DEFAULT 0,
                training_samples_generated INTEGER DEFAULT 0,
                last_processed DATETIME,
                processing_notes TEXT
            )
        """)
        
        # Clips table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS clips (
                clip_id TEXT PRIMARY KEY,
                video_id TEXT,
                start_time REAL,
                end_time REAL,
                duration REAL,
                clip_path TEXT,
                thumbnail_path TEXT,
                status TEXT DEFAULT 'unlabeled',
                gesture_label TEXT,
                confidence REAL DEFAULT 0.0,
                labeled_by TEXT,
                labeled_date DATETIME,
                verification_count INTEGER DEFAULT 0,
                notes TEXT,
                FOREIGN KEY (video_id) REFERENCES videos (video_id)
            )
        """)
        
        # Training sessions table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS training_sessions (
                session_id TEXT PRIMARY KEY,
                start_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                end_time DATETIME,
                videos_used TEXT,  -- JSON array of video IDs
                clips_used INTEGER,
                samples_generated INTEGER,
                model_accuracy REAL,
                notes TEXT,
                model_path TEXT
            )
        """)
        
        # URL blacklist table (for videos we don't want to process)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS url_blacklist (
                url TEXT PRIMARY KEY,
                reason TEXT,
                added_date DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        self.conn.commit()
    
    def extract_video_id(self, url: str) -> Optional[str]:
        """Extract YouTube video ID from URL"""
        try:
            parsed = urlparse(url)
            if parsed.hostname in ['www.youtube.com', 'youtube.com']:
                return parse_qs(parsed.query)['v'][0]
            elif parsed.hostname == 'youtu.be':
                return parsed.path[1:]
            return None
        except:
            return None
    
    def is_video_processed(self, url: str) -> bool:
        """Check if video has already been processed"""
        video_id = self.extract_video_id(url)
        if not video_id:
            return False
            
        cursor = self.conn.cursor()
        result = cursor.execute(
            "SELECT COUNT(*) FROM videos WHERE video_id = ?", 
            (video_id,)
        ).fetchone()
        
        return result[0] > 0
    
    def is_url_blacklisted(self, url: str) -> Tuple[bool, str]:
        """Check if URL is blacklisted"""
        cursor = self.conn.cursor()
        result = cursor.execute(
            "SELECT reason FROM url_blacklist WHERE url = ?", 
            (url,)
        ).fetchone()
        
        if result:
            return True, result[0]
        return False, ""
    
    def add_to_blacklist(self, url: str, reason: str):
        """Add URL to blacklist"""
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO url_blacklist (url, reason) VALUES (?, ?)",
            (url, reason)
        )
        self.conn.commit()
        self.logger.info(f"Added to blacklist: {url} - {reason}")
    
    def add_video_url(self, url: str) -> Dict[str, Any]:
        """Add video URL to processing queue"""
        try:
            # Check if URL is blacklisted
            is_blacklisted, reason = self.is_url_blacklisted(url)
            if is_blacklisted:
                return {
                    'success': False,
                    'error': f'URL is blacklisted: {reason}',
                    'video_id': None
                }
            
            # Check if already processed
            if self.is_video_processed(url):
                video_id = self.extract_video_id(url)
                return {
                    'success': False,
                    'error': 'Video already in system',
                    'video_id': video_id
                }
            
            # Get video info without downloading
            with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                info = ydl.extract_info(url, download=False)
                
                video_record = VideoRecord(
                    video_id=info['id'],
                    url=url,
                    title=info.get('title', 'Unknown'),
                    duration_seconds=info.get('duration', 0),
                    upload_date=info.get('upload_date', ''),
                    channel_name=info.get('uploader', 'Unknown'),
                    description=info.get('description', ''),
                    added_date=datetime.now(),
                    status=ProcessingStatus.PENDING
                )
                
                # Insert into database
                cursor = self.conn.cursor()
                cursor.execute("""
                    INSERT INTO videos (
                        video_id, url, title, duration_seconds, upload_date,
                        channel_name, description, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    video_record.video_id,
                    video_record.url,
                    video_record.title,
                    video_record.duration_seconds,
                    video_record.upload_date,
                    video_record.channel_name,
                    video_record.description,
                    video_record.status.value
                ))
                self.conn.commit()
                
                self.logger.info(f"Added video to queue: {video_record.title}")
                
                return {
                    'success': True,
                    'video_id': video_record.video_id,
                    'title': video_record.title,
                    'duration': video_record.duration_seconds
                }
                
        except Exception as e:
            self.logger.error(f"Failed to add video URL: {e}")
            return {
                'success': False,
                'error': str(e),
                'video_id': None
            }
    
    def download_video(self, video_id: str) -> Dict[str, Any]:
        """Download video from YouTube"""
        try:
            # Update status
            self._update_video_status(video_id, ProcessingStatus.DOWNLOADING)
            
            # Get video URL
            video_record = self._get_video_record(video_id)
            if not video_record:
                return {'success': False, 'error': 'Video not found'}
            
            # Download
            with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                ydl.download([video_record.url])
            
            # Find downloaded file
            video_files = list(self.videos_dir.glob(f"{video_id}.*"))
            video_files = [f for f in video_files if f.suffix not in ['.json', '.jpg', '.webp']]
            
            if not video_files:
                self._update_video_status(video_id, ProcessingStatus.FAILED, "Download file not found")
                return {'success': False, 'error': 'Downloaded file not found'}
            
            download_path = str(video_files[0])
            
            # Update database
            cursor = self.conn.cursor()
            cursor.execute(
                "UPDATE videos SET status = ?, download_path = ?, last_processed = ? WHERE video_id = ?",
                (ProcessingStatus.DOWNLOADED.value, download_path, datetime.now(), video_id)
            )
            self.conn.commit()
            
            self.logger.info(f"Downloaded video: {video_id}")
            
            return {
                'success': True,
                'download_path': download_path,
                'video_id': video_id
            }
            
        except Exception as e:
            self._update_video_status(video_id, ProcessingStatus.FAILED, str(e))
            self.logger.error(f"Failed to download video {video_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def extract_clips(self, video_id: str, clip_duration: int = 10) -> Dict[str, Any]:
        """Extract clips from video for labeling"""
        try:
            self._update_video_status(video_id, ProcessingStatus.PROCESSING)
            
            video_record = self._get_video_record(video_id)
            if not video_record or not video_record.download_path:
                return {'success': False, 'error': 'Video not downloaded'}
            
            # Load video
            video = VideoFileClip(video_record.download_path)
            duration = video.duration
            
            clips_created = 0
            clip_interval = clip_duration  # seconds between clip starts
            
            # Extract clips every N seconds
            for start_time in range(0, int(duration - clip_duration), clip_interval):
                end_time = start_time + clip_duration
                
                # Create clip ID
                clip_id = f"{video_id}_{start_time:04d}_{end_time:04d}"
                
                # Extract clip using updated moviepy API
                clip = video.subclipped(start_time, end_time)
                clip_path = self.clips_dir / f"{clip_id}.mp4"
                
                # Save clip with updated API
                clip.write_videofile(
                    str(clip_path),
                    logger=None,
                    audio=False,  # Skip audio to avoid codec issues
                    remove_temp=True
                )
                
                # Extract thumbnail (middle frame)
                thumbnail_time = start_time + (clip_duration / 2)
                thumbnail_path = self.thumbnails_dir / f"{clip_id}.jpg"
                
                frame = video.get_frame(thumbnail_time)
                cv2.imwrite(str(thumbnail_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                
                # Save clip record
                video_clip = VideoClip(
                    clip_id=clip_id,
                    video_id=video_id,
                    start_time=start_time,
                    end_time=end_time,
                    duration=clip_duration,
                    clip_path=str(clip_path),
                    thumbnail_path=str(thumbnail_path),
                    status=LabelingStatus.UNLABELED
                )
                
                # Insert into database
                cursor = self.conn.cursor()
                cursor.execute("""
                    INSERT INTO clips (
                        clip_id, video_id, start_time, end_time, duration,
                        clip_path, thumbnail_path, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    video_clip.clip_id,
                    video_clip.video_id,
                    video_clip.start_time,
                    video_clip.end_time,
                    video_clip.duration,
                    video_clip.clip_path,
                    video_clip.thumbnail_path,
                    video_clip.status.value
                ))
                
                clips_created += 1
                
                # Clean up clip object
                clip.close()
            
            video.close()
            
            # Update video record
            cursor.execute(
                "UPDATE videos SET status = ?, clips_count = ?, last_processed = ? WHERE video_id = ?",
                (ProcessingStatus.CLIPS_EXTRACTED.value, clips_created, datetime.now(), video_id)
            )
            self.conn.commit()
            
            self.logger.info(f"Extracted {clips_created} clips from video {video_id}")
            
            return {
                'success': True,
                'clips_created': clips_created,
                'video_id': video_id
            }
            
        except Exception as e:
            self._update_video_status(video_id, ProcessingStatus.FAILED, str(e))
            self.logger.error(f"Failed to extract clips from {video_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def get_unlabeled_clips(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get unlabeled clips for the labeling interface"""
        cursor = self.conn.cursor()
        clips = cursor.execute("""
            SELECT c.*, v.title as video_title, v.channel_name
            FROM clips c
            JOIN videos v ON c.video_id = v.video_id
            WHERE c.status = 'unlabeled'
            ORDER BY c.video_id, c.start_time
            LIMIT ?
        """, (limit,)).fetchall()
        
        results = []
        for clip in clips:
            results.append({
                'clip_id': clip[0],
                'video_id': clip[1],
                'start_time': clip[2],
                'end_time': clip[3],
                'duration': clip[4],
                'clip_path': clip[5],
                'thumbnail_path': clip[6],
                'video_title': clip[12],
                'channel_name': clip[13]
            })
        
        return results
    
    def label_clip(self, clip_id: str, gesture_label: str, confidence: float = 1.0, 
                   labeled_by: str = "manual", notes: str = "") -> bool:
        """Label a clip with a gesture"""
        try:
            # Validate gesture label
            if gesture_label not in [g.value for g in ControlGesture]:
                self.logger.error(f"Invalid gesture label: {gesture_label}")
                return False
            
            cursor = self.conn.cursor()
            cursor.execute("""
                UPDATE clips SET
                    status = 'labeled',
                    gesture_label = ?,
                    confidence = ?,
                    labeled_by = ?,
                    labeled_date = ?,
                    notes = ?
                WHERE clip_id = ?
            """, (
                gesture_label, confidence, labeled_by, 
                datetime.now(), notes, clip_id
            ))
            
            # Update video labeled count
            cursor.execute("""
                UPDATE videos SET labeled_clips = (
                    SELECT COUNT(*) FROM clips 
                    WHERE video_id = videos.video_id AND status = 'labeled'
                )
            """)
            
            self.conn.commit()
            
            self.logger.info(f"Labeled clip {clip_id} as {gesture_label}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to label clip {clip_id}: {e}")
            return False
    
    def get_training_statistics(self) -> Dict[str, Any]:
        """Get comprehensive training statistics"""
        cursor = self.conn.cursor()
        
        # Video statistics
        video_stats = cursor.execute("""
            SELECT status, COUNT(*) as count
            FROM videos
            GROUP BY status
        """).fetchall()
        
        # Clip statistics  
        clip_stats = cursor.execute("""
            SELECT status, COUNT(*) as count
            FROM clips
            GROUP BY status
        """).fetchall()
        
        # Gesture label distribution
        gesture_stats = cursor.execute("""
            SELECT gesture_label, COUNT(*) as count
            FROM clips
            WHERE gesture_label IS NOT NULL
            GROUP BY gesture_label
            ORDER BY count DESC
        """).fetchall()
        
        # Recent activity
        recent_videos = cursor.execute("""
            SELECT COUNT(*) FROM videos 
            WHERE added_date > datetime('now', '-7 days')
        """).fetchone()[0]
        
        recent_labels = cursor.execute("""
            SELECT COUNT(*) FROM clips 
            WHERE labeled_date > datetime('now', '-7 days')
        """).fetchone()[0]
        
        return {
            'video_statistics': {row[0]: row[1] for row in video_stats},
            'clip_statistics': {row[0]: row[1] for row in clip_stats},
            'gesture_distribution': {row[0]: row[1] for row in gesture_stats},
            'recent_activity': {
                'videos_added_week': recent_videos,
                'clips_labeled_week': recent_labels
            },
            'total_videos': sum(row[1] for row in video_stats),
            'total_clips': sum(row[1] for row in clip_stats),
            'labeled_clips': dict(clip_stats).get('labeled', 0)
        }
    
    def _get_video_record(self, video_id: str) -> Optional[VideoRecord]:
        """Get video record from database"""
        cursor = self.conn.cursor()
        result = cursor.execute(
            "SELECT * FROM videos WHERE video_id = ?", 
            (video_id,)
        ).fetchone()
        
        if not result:
            return None
            
        return VideoRecord(
            video_id=result[0],
            url=result[1],
            title=result[2],
            duration_seconds=result[3],
            upload_date=result[4],
            channel_name=result[5],
            description=result[6],
            added_date=datetime.fromisoformat(result[7]),
            status=ProcessingStatus(result[8]),
            download_path=result[9],
            clips_count=result[10],
            labeled_clips=result[11],
            training_samples_generated=result[12],
            last_processed=datetime.fromisoformat(result[13]) if result[13] else None,
            processing_notes=result[14] or ""
        )
    
    def _update_video_status(self, video_id: str, status: ProcessingStatus, notes: str = ""):
        """Update video processing status"""
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE videos SET status = ?, processing_notes = ?, last_processed = ? WHERE video_id = ?",
            (status.value, notes, datetime.now(), video_id)
        )
        self.conn.commit()
    
    def process_video_pipeline(self, url: str, clip_duration: int = 10) -> Dict[str, Any]:
        """Complete pipeline: add URL -> download -> auto-cut clips (no manual intervention)"""
        try:
            self.logger.info(f"🚀 Starting automatic video processing pipeline for: {url}")
            
            # Step 1: Add URL
            add_result = self.add_video_url(url)
            if not add_result['success']:
                return add_result
            
            video_id = add_result['video_id']
            
            # Step 2: Download
            download_result = self.download_video(video_id)
            if not download_result['success']:
                return download_result
            
            # Step 3: Automatic cutting (no manual intervention)
            auto_cut_result = self.auto_cut_video(video_id)
            if not auto_cut_result['success']:
                # If auto-cutting fails, try simple clip extraction as fallback
                self.logger.warning("Auto-cutting failed, falling back to simple extraction")
                clips_result = self.extract_clips(video_id, clip_duration)
                if not clips_result['success']:
                    return clips_result
                clips_created = clips_result['clips_created']
                cutting_method = "simple_fallback"
            else:
                clips_created = auto_cut_result['clips_created']
                cutting_method = auto_cut_result['cutting_method']
            
            return {
                'success': True,
                'video_id': video_id,
                'title': add_result['title'],
                'clips_created': clips_created,
                'cutting_method': cutting_method,
                'message': f"Successfully processed video with {cutting_method} and created {clips_created} clips"
            }
            
        except Exception as e:
            self.logger.error(f"Pipeline failed for {url}: {e}")
            return {'success': False, 'error': str(e)}
    
    def auto_cut_video(self, video_id: str) -> Dict[str, Any]:
        """Automatically cut video using timer detection and smart segmentation"""
        try:
            # Get video record
            cursor = self.conn.cursor()
            video_data = cursor.execute(
                "SELECT download_path FROM videos WHERE video_id = ?", 
                (video_id,)
            ).fetchone()
            
            if not video_data or not video_data[0]:
                return {'success': False, 'error': 'Video not downloaded'}
            
            video_path = video_data[0]
            
            self.logger.info(f"🤖 Auto-cutting video: {video_id}")
            
            # Use automatic video cutter
            auto_cutter = get_automatic_video_cutter()
            cut_result = auto_cutter.cut_video_automatic(video_path, video_id)
            
            if 'error' in cut_result:
                return {'success': False, 'error': cut_result['error']}
            
            clips_created = 0
            
            # Import the clips into our database
            for clip_info in cut_result.get('clips', []):
                clip_id = clip_info['clip_id']
                
                # Create thumbnail from clip
                thumbnail_path = self.thumbnails_dir / f"{clip_id}.jpg"
                try:
                    # Extract middle frame as thumbnail
                    clip_video = VideoFileClip(clip_info['clip_path'])
                    frame = clip_video.get_frame(clip_video.duration / 2)
                    cv2.imwrite(str(thumbnail_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    clip_video.close()
                except:
                    thumbnail_path = None
                
                # Create clip record
                video_clip = VideoClip(
                    clip_id=clip_id,
                    video_id=video_id,
                    start_time=clip_info['start_time'],
                    end_time=clip_info['end_time'],
                    duration=clip_info['duration'],
                    clip_path=clip_info['clip_path'],
                    thumbnail_path=str(thumbnail_path) if thumbnail_path else "",
                    status=LabelingStatus.UNLABELED
                )
                
                # Insert into database
                cursor.execute("""
                    INSERT INTO clips (
                        clip_id, video_id, start_time, end_time, duration,
                        clip_path, thumbnail_path, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    video_clip.clip_id,
                    video_clip.video_id,
                    video_clip.start_time,
                    video_clip.end_time,
                    video_clip.duration,
                    video_clip.clip_path,
                    video_clip.thumbnail_path,
                    video_clip.status.value
                ))
                
                clips_created += 1
            
            # Update video record
            cursor.execute(
                "UPDATE videos SET status = ?, clips_count = ?, last_processed = ? WHERE video_id = ?",
                (ProcessingStatus.CLIPS_EXTRACTED.value, clips_created, datetime.now(), video_id)
            )
            self.conn.commit()
            
            self.logger.info(f"✅ Auto-cut complete: {clips_created} clips created using {cut_result['cutting_method']}")
            
            # Automatic labeling
            if clips_created > 0:
                try:
                    self.logger.info(f"🏷️ Starting automatic labeling for {clips_created} clips")
                    auto_labels = self._auto_label_clips(video_id, cut_result.get('clips', []))
                    self.logger.info(f"✅ Auto-labeling complete: {len(auto_labels)} labels generated")
                except Exception as e:
                    self.logger.error(f"Auto-labeling failed: {e}")
            
            return {
                'success': True,
                'clips_created': clips_created,
                'cutting_method': cut_result['cutting_method'],
                'fight_segments_detected': cut_result.get('fight_segments_detected', 0)
            }
            
        except Exception as e:
            self._update_video_status(video_id, ProcessingStatus.FAILED, str(e))
            self.logger.error(f"Auto-cutting failed for {video_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def _auto_label_clips(self, video_id: str, clip_data: List[Dict]) -> List:
        """Automatically label clips using gesture recognition"""
        try:
            # Get video path
            cursor = self.conn.cursor()
            video_data = cursor.execute(
                "SELECT download_path FROM videos WHERE video_id = ?", 
                (video_id,)
            ).fetchone()
            
            if not video_data or not video_data[0]:
                return []
            
            video_path = video_data[0]
            
            # Use automatic gesture labeler
            auto_labeler = get_automatic_gesture_labeler()
            auto_labels = auto_labeler.auto_label_video(video_path, clip_data)
            
            # Apply high-confidence labels automatically
            applied_labels = 0
            for label in auto_labels:
                if label.confidence >= 0.8 and not label.needs_verification:
                    # Apply label automatically
                    success = self.label_clip(
                        label.clip_id,
                        label.gesture_type,
                        label.confidence,
                        "auto_labeler",
                        f"Auto-labeled via {label.method}"
                    )
                    if success:
                        applied_labels += 1
            
            # Save all labels (including unconfirmed ones) for review
            auto_labeler.save_auto_labels(auto_labels, video_id)
            
            self.logger.info(f"🏷️ Applied {applied_labels}/{len(auto_labels)} automatic labels")
            
            return auto_labels
            
        except Exception as e:
            self.logger.error(f"Auto-labeling failed for {video_id}: {e}")
            return []

# Global instance
youtube_training_manager = None

def initialize_youtube_training_manager(data_dir: str = "youtube_training_data"):
    """Initialize the YouTube training manager"""
    global youtube_training_manager
    youtube_training_manager = YouTubeTrainingManager(data_dir)
    return youtube_training_manager

def get_youtube_training_manager():
    """Get the global YouTube training manager"""
    global youtube_training_manager
    if youtube_training_manager is None:
        youtube_training_manager = initialize_youtube_training_manager()
    return youtube_training_manager