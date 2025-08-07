"""
Automatic Fight Segmentation System
Segments competition videos into individual fights based on timer detection
Includes manual fallback when automatic detection fails
"""

import cv2
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import moviepy.editor as mp
from datetime import datetime, timedelta

from fight_timer_detector import get_fight_timer_detector, FightSegment

@dataclass
class ProcessedFight:
    fight_id: str
    start_time_ms: int
    end_time_ms: int
    duration_ms: int
    fight_duration_seconds: int
    video_path: str
    confidence: float
    detection_method: str  # "automatic", "manual", "hybrid"
    clips_extracted: int = 0
    notes: str = ""

class FightSegmentationSystem:
    """
    Automatically segments competition videos into individual fights
    Uses timer detection with manual fallback options
    """
    
    def __init__(self, data_dir: str = "fight_segmentation_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.fights_dir = self.data_dir / "fights"
        self.clips_dir = self.data_dir / "clips"
        self.analysis_dir = self.data_dir / "analysis"
        
        for dir in [self.fights_dir, self.clips_dir, self.analysis_dir]:
            dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self.timer_detector = get_fight_timer_detector()
        
        # Default parameters
        self.min_fight_duration_seconds = 30   # Minimum fight length
        self.max_fight_duration_seconds = 720  # Maximum 12 minutes
        self.clip_duration_seconds = 10        # Extract 10s clips
        self.clip_overlap_seconds = 2          # 2s overlap between clips
        
    def segment_video_automatic(self, video_path: str, 
                               video_id: str = None) -> List[ProcessedFight]:
        """
        Automatically segment video using timer detection
        
        Args:
            video_path: Path to competition video
            video_id: Optional video identifier
            
        Returns:
            List of processed fight segments
        """
        
        if video_id is None:
            video_id = Path(video_path).stem
            
        self.logger.info(f"🤖 Starting automatic segmentation: {video_path}")
        
        try:
            # Detect timer-based segments
            fight_segments = self.timer_detector.detect_fight_segments(
                video_path, sample_interval_seconds=2.0
            )
            
            if not fight_segments:
                self.logger.warning("❌ No fight segments detected automatically")
                return self._fallback_to_manual_segmentation(video_path, video_id)
            
            # Process each detected segment
            processed_fights = []
            
            for i, segment in enumerate(fight_segments):
                fight_id = f"{video_id}_fight_{i+1:02d}"
                
                # Validate segment
                if not self._validate_fight_segment(segment):
                    self.logger.warning(f"⚠️  Segment {i+1} failed validation, skipping")
                    continue
                
                # Extract fight video
                fight_video_path = self._extract_fight_segment(
                    video_path, segment, fight_id
                )
                
                if fight_video_path:
                    # Create processed fight record
                    processed_fight = ProcessedFight(
                        fight_id=fight_id,
                        start_time_ms=segment.start_time_ms,
                        end_time_ms=segment.end_time_ms,
                        duration_ms=segment.duration_ms,
                        fight_duration_seconds=segment.fight_duration_seconds,
                        video_path=str(fight_video_path),
                        confidence=segment.confidence,
                        detection_method="automatic"
                    )
                    
                    # Extract training clips from this fight
                    clips_count = self._extract_training_clips(
                        fight_video_path, fight_id
                    )
                    processed_fight.clips_extracted = clips_count
                    
                    processed_fights.append(processed_fight)
                    
                    self.logger.info(f"✅ Fight {i+1}: {segment.duration_ms/1000:.1f}s, "
                                   f"confidence: {segment.confidence:.2f}, "
                                   f"clips: {clips_count}")
            
            # Save segmentation analysis
            self._save_segmentation_analysis(video_path, video_id, processed_fights)
            
            self.logger.info(f"🎉 Automatic segmentation complete: {len(processed_fights)} fights")
            
            return processed_fights
            
        except Exception as e:
            self.logger.error(f"Automatic segmentation failed: {e}")
            return self._fallback_to_manual_segmentation(video_path, video_id)
    
    def _validate_fight_segment(self, segment: FightSegment) -> bool:
        """Validate that a detected segment looks like a real fight"""
        
        # Duration checks
        duration_seconds = segment.duration_ms / 1000
        if duration_seconds < self.min_fight_duration_seconds:
            return False
        if duration_seconds > self.max_fight_duration_seconds:
            return False
            
        # Confidence check
        if segment.confidence < 0.4:
            return False
        
        # Timer consistency check
        if len(segment.timer_detections) < 3:  # Need multiple timer readings
            return False
            
        return True
    
    def _extract_fight_segment(self, source_video: str, segment: FightSegment, 
                              fight_id: str) -> Optional[Path]:
        """Extract individual fight segment as separate video file"""
        
        try:
            # Add padding before/after fight
            padding_ms = 5000  # 5 seconds padding
            start_time = max(0, segment.start_time_ms - padding_ms) / 1000
            end_time = (segment.end_time_ms + padding_ms) / 1000
            
            # Load video and extract segment
            video = mp.VideoFileClip(source_video)
            fight_clip = video.subclip(start_time, min(end_time, video.duration))
            
            # Output path
            output_path = self.fights_dir / f"{fight_id}.mp4"
            
            # Export fight segment
            fight_clip.write_videofile(
                str(output_path),
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                verbose=False,
                logger=None
            )
            
            # Cleanup
            fight_clip.close()
            video.close()
            
            self.logger.info(f"📹 Fight extracted: {output_path}")
            
            return output_path
            
        except Exception as e:
            self.logger.error(f"Failed to extract fight segment {fight_id}: {e}")
            return None
    
    def _extract_training_clips(self, fight_video_path: Path, fight_id: str) -> int:
        """Extract training clips from a fight segment"""
        
        try:
            video = mp.VideoFileClip(str(fight_video_path))
            duration = video.duration
            clips_extracted = 0
            
            # Extract overlapping clips
            start_time = 0
            while start_time + self.clip_duration_seconds <= duration:
                end_time = start_time + self.clip_duration_seconds
                
                # Extract clip
                clip = video.subclip(start_time, end_time)
                
                # Generate clip filename
                clip_id = f"{fight_id}_clip_{clips_extracted:03d}_{int(start_time):03d}_{int(end_time):03d}"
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
                clips_extracted += 1
                
                # Move to next clip with overlap
                start_time += (self.clip_duration_seconds - self.clip_overlap_seconds)
            
            video.close()
            
            self.logger.info(f"🎬 Extracted {clips_extracted} clips from {fight_id}")
            
            return clips_extracted
            
        except Exception as e:
            self.logger.error(f"Failed to extract clips from {fight_id}: {e}")
            return 0
    
    def _fallback_to_manual_segmentation(self, video_path: str, 
                                       video_id: str) -> List[ProcessedFight]:
        """Fallback to manual segmentation when automatic detection fails"""
        
        self.logger.info("🔧 Falling back to manual segmentation")
        
        # Get video properties
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps
        cap.release()
        
        # Create manual segmentation options based on common fight patterns
        manual_segments = self._generate_manual_segments(duration_seconds, video_id)
        
        # Process each manual segment
        processed_fights = []
        
        for i, segment_info in enumerate(manual_segments):
            fight_id = f"{video_id}_manual_{i+1:02d}"
            
            # Create fake FightSegment for processing
            fake_segment = FightSegment(
                start_time_ms=segment_info['start_ms'],
                end_time_ms=segment_info['end_ms'],
                duration_ms=segment_info['duration_ms'],
                fight_duration_seconds=segment_info['fight_duration'],
                confidence=0.5,  # Manual segments get medium confidence
                timer_detections=[]
            )
            
            # Extract fight segment
            fight_video_path = self._extract_fight_segment(
                video_path, fake_segment, fight_id
            )
            
            if fight_video_path:
                processed_fight = ProcessedFight(
                    fight_id=fight_id,
                    start_time_ms=fake_segment.start_time_ms,
                    end_time_ms=fake_segment.end_time_ms,
                    duration_ms=fake_segment.duration_ms,
                    fight_duration_seconds=fake_segment.fight_duration_seconds,
                    video_path=str(fight_video_path),
                    confidence=0.5,
                    detection_method="manual",
                    notes="Manual fallback segmentation"
                )
                
                # Extract training clips
                clips_count = self._extract_training_clips(fight_video_path, fight_id)
                processed_fight.clips_extracted = clips_count
                
                processed_fights.append(processed_fight)
        
        self.logger.info(f"📋 Manual segmentation complete: {len(processed_fights)} segments")
        
        return processed_fights
    
    def _generate_manual_segments(self, total_duration_seconds: float, 
                                video_id: str) -> List[Dict[str, Any]]:
        """Generate reasonable manual segments when auto-detection fails"""
        
        segments = []
        
        # Strategy 1: Assume entire video is one long fight (common for single matches)
        if total_duration_seconds <= 720:  # Less than 12 minutes
            segments.append({
                'start_ms': 10000,  # Skip first 10 seconds (intro)
                'end_ms': int((total_duration_seconds - 10) * 1000),
                'duration_ms': int((total_duration_seconds - 20) * 1000),
                'fight_duration': int(total_duration_seconds - 20),
                'method': 'single_fight'
            })
        
        # Strategy 2: Split into multiple potential fights (tournament footage)
        else:
            # Common fight durations to try
            fight_durations = [300, 360, 480]  # 5, 6, 8 minutes
            
            current_time = 30  # Skip first 30 seconds
            fight_number = 1
            
            while current_time + 60 < total_duration_seconds:  # At least 1 minute left
                # Pick most likely fight duration
                remaining_time = total_duration_seconds - current_time
                
                if remaining_time >= 480:
                    fight_duration = 480  # 8 minutes
                elif remaining_time >= 360:
                    fight_duration = 360  # 6 minutes
                else:
                    fight_duration = min(300, int(remaining_time - 30))  # 5 minutes or remaining
                
                # Add padding around fight
                padding = 30
                segment_start = current_time
                segment_end = current_time + fight_duration + padding * 2
                
                segments.append({
                    'start_ms': int(segment_start * 1000),
                    'end_ms': int(min(segment_end, total_duration_seconds) * 1000),
                    'duration_ms': int((segment_end - segment_start) * 1000),
                    'fight_duration': fight_duration,
                    'method': f'multi_fight_{fight_number}'
                })
                
                # Move to next potential fight (assume some break time)
                current_time += fight_duration + 120  # 2 minute break between fights
                fight_number += 1
                
                if fight_number > 10:  # Safety limit
                    break
        
        self.logger.info(f"📋 Generated {len(segments)} manual segments")
        
        return segments
    
    def _save_segmentation_analysis(self, video_path: str, video_id: str, 
                                  processed_fights: List[ProcessedFight]) -> None:
        """Save segmentation analysis results"""
        
        analysis_data = {
            'video_path': str(video_path),
            'video_id': video_id,
            'analysis_timestamp': datetime.now().isoformat(),
            'total_fights': len(processed_fights),
            'fights': []
        }
        
        for fight in processed_fights:
            fight_data = {
                'fight_id': fight.fight_id,
                'start_time_ms': fight.start_time_ms,
                'end_time_ms': fight.end_time_ms,
                'duration_ms': fight.duration_ms,
                'duration_human': str(timedelta(milliseconds=fight.duration_ms)),
                'fight_duration_seconds': fight.fight_duration_seconds,
                'fight_duration_human': f"{fight.fight_duration_seconds//60}:{fight.fight_duration_seconds%60:02d}",
                'confidence': fight.confidence,
                'detection_method': fight.detection_method,
                'clips_extracted': fight.clips_extracted,
                'video_path': fight.video_path,
                'notes': fight.notes
            }
            analysis_data['fights'].append(fight_data)
        
        # Save analysis
        analysis_path = self.analysis_dir / f"{video_id}_segmentation.json"
        with open(analysis_path, 'w') as f:
            json.dump(analysis_data, f, indent=2)
        
        self.logger.info(f"💾 Segmentation analysis saved: {analysis_path}")
    
    def segment_video_with_manual_override(self, video_path: str, 
                                         manual_segments: List[Dict[str, Any]],
                                         video_id: str = None) -> List[ProcessedFight]:
        """
        Segment video using manually specified time ranges
        
        Args:
            video_path: Path to video
            manual_segments: List of dicts with 'start_seconds', 'end_seconds', 'fight_duration'
            video_id: Optional video ID
            
        Returns:
            List of processed fights
        """
        
        if video_id is None:
            video_id = Path(video_path).stem
            
        self.logger.info(f"✋ Manual segmentation with {len(manual_segments)} segments")
        
        processed_fights = []
        
        for i, segment_info in enumerate(manual_segments):
            fight_id = f"{video_id}_manual_{i+1:02d}"
            
            # Convert to our format
            start_ms = int(segment_info['start_seconds'] * 1000)
            end_ms = int(segment_info['end_seconds'] * 1000)
            
            fake_segment = FightSegment(
                start_time_ms=start_ms,
                end_time_ms=end_ms,
                duration_ms=end_ms - start_ms,
                fight_duration_seconds=segment_info.get('fight_duration', 300),
                confidence=1.0,  # Manual segments are high confidence
                timer_detections=[]
            )
            
            # Extract and process
            fight_video_path = self._extract_fight_segment(video_path, fake_segment, fight_id)
            
            if fight_video_path:
                processed_fight = ProcessedFight(
                    fight_id=fight_id,
                    start_time_ms=start_ms,
                    end_time_ms=end_ms,
                    duration_ms=end_ms - start_ms,
                    fight_duration_seconds=segment_info.get('fight_duration', 300),
                    video_path=str(fight_video_path),
                    confidence=1.0,
                    detection_method="manual_override",
                    notes=segment_info.get('notes', '')
                )
                
                clips_count = self._extract_training_clips(fight_video_path, fight_id)
                processed_fight.clips_extracted = clips_count
                
                processed_fights.append(processed_fight)
        
        # Save analysis
        self._save_segmentation_analysis(video_path, video_id, processed_fights)
        
        self.logger.info(f"✅ Manual override complete: {len(processed_fights)} fights")
        
        return processed_fights

# Global instance
fight_segmentation_system = None

def initialize_fight_segmentation_system():
    """Initialize the fight segmentation system"""
    global fight_segmentation_system
    fight_segmentation_system = FightSegmentationSystem()
    return fight_segmentation_system

def get_fight_segmentation_system():
    """Get the global fight segmentation system"""
    global fight_segmentation_system
    if fight_segmentation_system is None:
        fight_segmentation_system = initialize_fight_segmentation_system()
    return fight_segmentation_system