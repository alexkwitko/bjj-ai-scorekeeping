"""
Automatic Video Cutter for BJJ Competition Videos
No manual intervention - just cuts videos into clips automatically
Uses timer detection when possible, otherwise cuts everything into segments
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
try:
    import moviepy
    from moviepy import VideoFileClip, CompositeVideoClip
except ImportError:
    moviepy = None
    VideoFileClip = None
    CompositeVideoClip = None
from fight_timer_detector import get_fight_timer_detector

class AutomaticVideoCutter:
    """
    Automatically cuts competition videos into training clips
    No manual intervention required - processes everything it finds
    """
    
    def __init__(self, data_dir: str = "auto_cut_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.clips_dir = self.data_dir / "clips"
        self.clips_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self.timer_detector = get_fight_timer_detector()
        
        # Cutting parameters
        self.clip_duration_seconds = 10      # Standard 10-second clips
        self.clip_overlap_seconds = 2        # 2-second overlap
        self.skip_intro_seconds = 30         # Skip first 30 seconds
        self.skip_outro_seconds = 15         # Skip last 15 seconds
        
    def cut_video_automatic(self, video_path: str, video_id: str = None) -> Dict[str, Any]:
        """
        Automatically cut video into training clips
        
        Args:
            video_path: Path to video file
            video_id: Optional video identifier
            
        Returns:
            Dictionary with cutting results
        """
        
        if video_id is None:
            video_id = Path(video_path).stem
            
        self.logger.info(f"✂️ Auto-cutting video: {video_path}")
        
        results = {
            'video_id': video_id,
            'video_path': str(video_path),
            'clips_created': 0,
            'total_duration_seconds': 0,
            'cutting_method': 'unknown',
            'fight_segments_detected': 0,
            'clips': []
        }
        
        try:
            # Get video properties
            video_info = self._get_video_info(video_path)
            results['total_duration_seconds'] = video_info['duration_seconds']
            
            self.logger.info(f"📊 Video: {video_info['duration_seconds']:.1f}s, "
                           f"{video_info['fps']:.1f} fps")
            
            # Try timer-based cutting first
            fight_segments = []
            try:
                fight_segments = self.timer_detector.detect_fight_segments(
                    video_path, sample_interval_seconds=3.0
                )
                results['fight_segments_detected'] = len(fight_segments)
                
                if fight_segments:
                    self.logger.info(f"⏱️ Found {len(fight_segments)} timer-based segments")
                    clips = self._cut_timer_based_segments(video_path, video_id, fight_segments)
                    results['cutting_method'] = 'timer_based'
                    results['clips'] = clips
                    results['clips_created'] = len(clips)
                    
                    if clips:
                        self.logger.info(f"✅ Timer-based cutting successful: {len(clips)} clips")
                        return results
                        
            except Exception as e:
                self.logger.warning(f"Timer detection failed: {e}")
            
            # Fall back to simple time-based cutting
            self.logger.info("📐 Falling back to time-based cutting")
            clips = self._cut_time_based_segments(video_path, video_id, video_info)
            results['cutting_method'] = 'time_based'
            results['clips'] = clips
            results['clips_created'] = len(clips)
            
            self.logger.info(f"✅ Time-based cutting complete: {len(clips)} clips")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Video cutting failed: {e}")
            results['error'] = str(e)
            return results
    
    def _get_video_info(self, video_path: str) -> Dict[str, Any]:
        """Get basic video information"""
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps if fps > 0 else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        cap.release()
        
        return {
            'fps': fps,
            'total_frames': total_frames,
            'duration_seconds': duration_seconds,
            'width': width,
            'height': height
        }
    
    def _cut_timer_based_segments(self, video_path: str, video_id: str, 
                                 fight_segments: List) -> List[Dict[str, Any]]:
        """Cut clips from timer-detected fight segments"""
        
        clips = []
        
        try:
            video = VideoFileClip(video_path)
            
            for segment_idx, segment in enumerate(fight_segments):
                # Convert to seconds
                start_time = max(0, (segment.start_time_ms / 1000) - 5)  # 5s padding
                end_time = min(video.duration, (segment.end_time_ms / 1000) + 5)
                
                self.logger.info(f"⚔️ Processing fight segment {segment_idx + 1}: "
                               f"{start_time:.1f}s to {end_time:.1f}s")
                
                # Extract clips from this fight segment
                segment_clips = self._extract_clips_from_timerange(
                    video, video_id, start_time, end_time, f"fight{segment_idx+1}"
                )
                
                clips.extend(segment_clips)
            
            video.close()
            
        except Exception as e:
            self.logger.error(f"Timer-based cutting failed: {e}")
            
        return clips
    
    def _cut_time_based_segments(self, video_path: str, video_id: str, 
                               video_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Cut clips using simple time-based approach"""
        
        clips = []
        duration = video_info['duration_seconds']
        
        # Calculate usable time range
        start_time = self.skip_intro_seconds
        end_time = max(start_time + 60, duration - self.skip_outro_seconds)
        
        self.logger.info(f"📐 Cutting from {start_time}s to {end_time}s")
        
        try:
            video = VideoFileClip(video_path)
            
            # Extract clips from entire usable range
            clips = self._extract_clips_from_timerange(
                video, video_id, start_time, end_time, "auto"
            )
            
            video.close()
            
        except Exception as e:
            self.logger.error(f"Time-based cutting failed: {e}")
            
        return clips
    
    def _extract_clips_from_timerange(self, video: VideoFileClip, video_id: str,
                                    start_time: float, end_time: float, 
                                    segment_name: str) -> List[Dict[str, Any]]:
        """Extract overlapping clips from a time range"""
        
        clips = []
        current_time = start_time
        clip_number = 0
        
        while current_time + self.clip_duration_seconds <= end_time:
            clip_end_time = current_time + self.clip_duration_seconds
            
            try:
                # Extract clip
                clip = video.subclip(current_time, clip_end_time)
                
                # Generate clip filename
                clip_id = f"{video_id}_{segment_name}_{clip_number:03d}_{int(current_time):04d}_{int(clip_end_time):04d}"
                clip_path = self.clips_dir / f"{clip_id}.mp4"
                
                # Export clip
                clip.write_videofile(
                    str(clip_path),
                    codec='libx264',
                    audio_codec='aac',
                    temp_audiofile='temp-audio.m4a',
                    remove_temp=True,
                    verbose=False,
                    logger=None
                )
                
                clip.close()
                
                # Record clip info
                clip_info = {
                    'clip_id': clip_id,
                    'clip_path': str(clip_path),
                    'start_time': current_time,
                    'end_time': clip_end_time,
                    'duration': self.clip_duration_seconds,
                    'segment_name': segment_name
                }
                
                clips.append(clip_info)
                clip_number += 1
                
                # Progress logging
                if clip_number % 10 == 0:
                    self.logger.info(f"📹 Created {clip_number} clips from {segment_name}")
                
                # Move to next clip position (with overlap)
                current_time += (self.clip_duration_seconds - self.clip_overlap_seconds)
                
            except Exception as e:
                self.logger.error(f"Failed to create clip at {current_time:.1f}s: {e}")
                # Skip this clip and continue
                current_time += self.clip_duration_seconds
                continue
        
        self.logger.info(f"✂️ Extracted {len(clips)} clips from {segment_name} segment")
        
        return clips
    
    def cut_multiple_videos(self, video_paths: List[str]) -> Dict[str, Any]:
        """Cut multiple videos automatically"""
        
        self.logger.info(f"🎬 Auto-cutting {len(video_paths)} videos")
        
        overall_results = {
            'videos_processed': 0,
            'total_clips_created': 0,
            'successful_videos': [],
            'failed_videos': [],
            'results': []
        }
        
        for video_path in video_paths:
            try:
                result = self.cut_video_automatic(video_path)
                
                if 'error' not in result:
                    overall_results['videos_processed'] += 1
                    overall_results['total_clips_created'] += result['clips_created']
                    overall_results['successful_videos'].append(video_path)
                else:
                    overall_results['failed_videos'].append({
                        'path': video_path,
                        'error': result['error']
                    })
                
                overall_results['results'].append(result)
                
            except Exception as e:
                self.logger.error(f"Failed to process {video_path}: {e}")
                overall_results['failed_videos'].append({
                    'path': video_path,
                    'error': str(e)
                })
        
        self.logger.info(f"🎉 Batch cutting complete: "
                        f"{overall_results['videos_processed']} videos, "
                        f"{overall_results['total_clips_created']} clips")
        
        return overall_results
    
    def get_clips_for_labeling(self) -> List[Dict[str, Any]]:
        """Get list of all clips ready for labeling"""
        
        clips = []
        
        for clip_file in self.clips_dir.glob("*.mp4"):
            clips.append({
                'clip_id': clip_file.stem,
                'clip_path': str(clip_file),
                'file_size': clip_file.stat().st_size,
                'status': 'unlabeled'
            })
        
        return clips

# Global instance
automatic_video_cutter = None

def initialize_automatic_video_cutter():
    """Initialize the automatic video cutter"""
    global automatic_video_cutter
    automatic_video_cutter = AutomaticVideoCutter()
    return automatic_video_cutter

def get_automatic_video_cutter():
    """Get the global automatic video cutter"""
    global automatic_video_cutter
    if automatic_video_cutter is None:
        automatic_video_cutter = initialize_automatic_video_cutter()
    return automatic_video_cutter