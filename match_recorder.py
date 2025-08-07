#!/usr/bin/env python3
"""
Match Recording and Replay System
Records BJJ matches with synchronized video, scoring, and analytics
"""

import cv2
import json
import os
import time
import threading
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np
from collections import deque
import sqlite3
import logging

class MatchRecorder:
    """Comprehensive match recording system for BJJ AI"""
    
    def __init__(self, storage_path="recordings", max_recording_minutes=30):
        self.storage_path = storage_path
        self.max_recording_minutes = max_recording_minutes
        self.recording = False
        self.current_match_id = None
        
        # Recording components
        self.video_writer = None
        self.audio_writer = None
        self.score_log = []
        self.event_log = []
        self.frame_buffer = deque(maxlen=30*60*max_recording_minutes)  # 30 FPS buffer
        
        # Match data
        self.match_data = {}
        self.competitors = {}
        self.referee_data = {}
        self.round_data = []
        
        # Recording settings
        self.fps = 30
        self.resolution = (1920, 1080)
        self.video_format = 'mp4v'
        self.compression_quality = 0.8
        
        # Sync and timing
        self.start_time = None
        self.pause_times = []
        self.resume_times = []
        self.total_pause_duration = 0
        
        # Database for match metadata
        self.db_path = os.path.join(storage_path, 'matches.db')
        self._init_database()
        self._ensure_storage_directory()
        
        # Background recording thread
        self.recording_thread = None
        self.should_record = False
        
    def _ensure_storage_directory(self):
        """Ensure storage directory exists"""
        os.makedirs(self.storage_path, exist_ok=True)
        os.makedirs(os.path.join(self.storage_path, 'videos'), exist_ok=True)
        os.makedirs(os.path.join(self.storage_path, 'data'), exist_ok=True)
        os.makedirs(os.path.join(self.storage_path, 'thumbnails'), exist_ok=True)
        
    def _init_database(self):
        """Initialize SQLite database for match metadata"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS matches (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        date TEXT NOT NULL,
                        duration INTEGER,
                        competitor1_name TEXT,
                        competitor1_belt TEXT,
                        competitor1_team TEXT,
                        competitor2_name TEXT,
                        competitor2_belt TEXT,
                        competitor2_team TEXT,
                        division TEXT,
                        weight_class TEXT,
                        final_score TEXT,
                        winner TEXT,
                        finish_type TEXT,
                        video_path TEXT,
                        data_path TEXT,
                        thumbnail_path TEXT,
                        created_at TEXT,
                        file_size INTEGER
                    )
                ''')
                
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS match_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_id TEXT,
                        timestamp REAL,
                        event_type TEXT,
                        description TEXT,
                        data TEXT,
                        FOREIGN KEY (match_id) REFERENCES matches (id)
                    )
                ''')
                
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS score_changes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_id TEXT,
                        timestamp REAL,
                        competitor TEXT,
                        score_type TEXT,
                        points INTEGER,
                        total_score INTEGER,
                        referee_confidence REAL,
                        FOREIGN KEY (match_id) REFERENCES matches (id)
                    )
                ''')
                
        except Exception as e:
            logging.error(f"Error initializing database: {e}")
    
    def start_recording(self, match_info: Dict) -> str:
        """Start recording a new match"""
        try:
            if self.recording:
                self.stop_recording()
                
            # Generate unique match ID
            self.current_match_id = str(uuid.uuid4())
            self.start_time = time.time()
            
            # Store match information
            self.match_data = {
                'id': self.current_match_id,
                'title': match_info.get('title', 'BJJ Match'),
                'date': datetime.now().isoformat(),
                'competitors': match_info.get('competitors', {}),
                'division': match_info.get('division', 'Unknown'),
                'weight_class': match_info.get('weight_class', 'Unknown'),
                'tournament': match_info.get('tournament', 'Training'),
                'referee': match_info.get('referee', 'Unknown')
            }
            
            # Reset recording data
            self.score_log = []
            self.event_log = []
            self.frame_buffer.clear()
            self.pause_times = []
            self.resume_times = []
            self.total_pause_duration = 0
            
            # Setup video recording
            self._setup_video_recording()
            
            # Start background recording
            self.recording = True
            self.should_record = True
            self.recording_thread = threading.Thread(
                target=self._recording_loop,
                daemon=True
            )
            self.recording_thread.start()
            
            self._log_event('match_start', 'Match recording started', self.match_data)
            
            print(f"✅ Started recording match: {self.current_match_id}")
            return self.current_match_id
            
        except Exception as e:
            logging.error(f"Error starting recording: {e}")
            return None
    
    def _setup_video_recording(self):
        """Setup video writer"""
        try:
            video_path = os.path.join(
                self.storage_path, 
                'videos', 
                f'{self.current_match_id}.mp4'
            )
            
            fourcc = cv2.VideoWriter_fourcc(*self.video_format)
            self.video_writer = cv2.VideoWriter(
                video_path,
                fourcc,
                self.fps,
                self.resolution
            )
            
            if not self.video_writer.isOpened():
                raise Exception("Failed to initialize video writer")
                
        except Exception as e:
            logging.error(f"Error setting up video recording: {e}")
            self.video_writer = None
    
    def _recording_loop(self):
        """Background recording loop"""
        while self.should_record:
            try:
                if self.frame_buffer and self.video_writer:
                    frame = self.frame_buffer.popleft()
                    self.video_writer.write(frame)
                    
                time.sleep(1/self.fps)  # Maintain FPS
                
            except Exception as e:
                logging.error(f"Error in recording loop: {e}")
                time.sleep(0.1)
    
    def add_frame(self, frame: np.ndarray):
        """Add frame to recording buffer"""
        if not self.recording:
            return
            
        try:
            # Resize frame to recording resolution if needed
            if frame.shape[:2] != self.resolution[::-1]:
                frame = cv2.resize(frame, self.resolution)
                
            # Add timestamp overlay
            timestamp = self._get_match_time()
            cv2.putText(frame, timestamp, (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Add to buffer
            self.frame_buffer.append(frame.copy())
            
        except Exception as e:
            logging.error(f"Error adding frame: {e}")
    
    def record_score_change(self, competitor: str, score_type: str, 
                          points: int, confidence: float = 1.0):
        """Record a scoring event"""
        if not self.recording:
            return
            
        try:
            timestamp = time.time() - self.start_time
            
            score_event = {
                'timestamp': timestamp,
                'competitor': competitor,
                'score_type': score_type,
                'points': points,
                'confidence': confidence,
                'match_time': self._get_match_time()
            }
            
            self.score_log.append(score_event)
            
            # Save to database
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    INSERT INTO score_changes 
                    (match_id, timestamp, competitor, score_type, points, total_score, referee_confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    self.current_match_id,
                    timestamp,
                    competitor,
                    score_type,
                    points,
                    self._calculate_total_score(competitor),
                    confidence
                ))
            
            self._log_event(
                'score_change',
                f'{competitor} scored {points} points ({score_type})',
                score_event
            )
            
        except Exception as e:
            logging.error(f"Error recording score change: {e}")
    
    def record_event(self, event_type: str, description: str, data: Dict = None):
        """Record a match event"""
        if not self.recording:
            return
            
        try:
            timestamp = time.time() - self.start_time
            
            event = {
                'timestamp': timestamp,
                'event_type': event_type,
                'description': description,
                'data': data or {},
                'match_time': self._get_match_time()
            }
            
            self.event_log.append(event)
            self._log_event(event_type, description, event)
            
        except Exception as e:
            logging.error(f"Error recording event: {e}")
    
    def _log_event(self, event_type: str, description: str, data: Dict):
        """Log event to database"""
        try:
            timestamp = time.time() - self.start_time if self.start_time else 0
            
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    INSERT INTO match_events (match_id, timestamp, event_type, description, data)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    self.current_match_id,
                    timestamp,
                    event_type,
                    description,
                    json.dumps(data)
                ))
                
        except Exception as e:
            logging.error(f"Error logging event: {e}")
    
    def pause_recording(self):
        """Pause recording"""
        if self.recording and not self.pause_times:
            self.pause_times.append(time.time())
            self.record_event('pause', 'Recording paused')
    
    def resume_recording(self):
        """Resume recording"""
        if self.recording and self.pause_times:
            pause_start = self.pause_times.pop()
            pause_duration = time.time() - pause_start
            self.total_pause_duration += pause_duration
            self.record_event('resume', f'Recording resumed after {pause_duration:.1f}s pause')
    
    def stop_recording(self) -> Dict:
        """Stop recording and finalize match"""
        if not self.recording:
            return {}
            
        try:
            # Stop recording
            self.recording = False
            self.should_record = False
            
            # Wait for recording thread to finish
            if self.recording_thread:
                self.recording_thread.join(timeout=5.0)
            
            # Finalize video
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            
            # Calculate match duration
            end_time = time.time()
            total_duration = end_time - self.start_time - self.total_pause_duration
            
            # Save match data
            match_summary = self._finalize_match_data(total_duration)
            
            # Generate thumbnail
            self._generate_thumbnail()
            
            # Save to database
            self._save_match_to_database(match_summary)
            
            self._log_event('match_end', 'Match recording completed', match_summary)
            
            print(f"✅ Recording completed: {match_summary['title']}")
            print(f"Duration: {total_duration/60:.1f} minutes")
            print(f"File: {match_summary['video_path']}")
            
            return match_summary
            
        except Exception as e:
            logging.error(f"Error stopping recording: {e}")
            return {}
    
    def _finalize_match_data(self, duration: float) -> Dict:
        """Finalize and save match data"""
        try:
            video_path = os.path.join(self.storage_path, 'videos', f'{self.current_match_id}.mp4')
            data_path = os.path.join(self.storage_path, 'data', f'{self.current_match_id}.json')
            
            # Calculate final scores
            final_scores = self._calculate_final_scores()
            winner = self._determine_winner(final_scores)
            
            match_summary = {
                **self.match_data,
                'duration': duration,
                'final_scores': final_scores,
                'winner': winner,
                'total_events': len(self.event_log),
                'total_score_changes': len(self.score_log),
                'video_path': video_path,
                'data_path': data_path,
                'file_size': os.path.getsize(video_path) if os.path.exists(video_path) else 0
            }
            
            # Save detailed match data
            detailed_data = {
                'match_info': match_summary,
                'score_log': self.score_log,
                'event_log': self.event_log,
                'round_data': self.round_data,
                'statistics': self._generate_match_statistics()
            }
            
            with open(data_path, 'w') as f:
                json.dump(detailed_data, f, indent=2, default=str)
            
            return match_summary
            
        except Exception as e:
            logging.error(f"Error finalizing match data: {e}")
            return self.match_data
    
    def _calculate_total_score(self, competitor: str) -> int:
        """Calculate total score for a competitor"""
        total = 0
        for event in self.score_log:
            if event['competitor'] == competitor:
                total += event['points']
        return total
    
    def _calculate_final_scores(self) -> Dict:
        """Calculate final scores for all competitors"""
        scores = {}
        for event in self.score_log:
            competitor = event['competitor']
            if competitor not in scores:
                scores[competitor] = {'points': 0, 'advantages': 0, 'penalties': 0}
            
            if event['score_type'] in ['takedown', 'sweep', 'guard_pass', 'mount', 'back_control']:
                scores[competitor]['points'] += event['points']
            elif event['score_type'] == 'advantage':
                scores[competitor]['advantages'] += 1
            elif event['score_type'] == 'penalty':
                scores[competitor]['penalties'] += 1
                
        return scores
    
    def _determine_winner(self, scores: Dict) -> str:
        """Determine match winner based on scores"""
        if not scores:
            return 'No contest'
            
        max_points = max(scores[comp]['points'] for comp in scores)
        winners = [comp for comp in scores if scores[comp]['points'] == max_points]
        
        if len(winners) == 1:
            return winners[0]
        
        # Tiebreaker: fewer penalties
        min_penalties = min(scores[comp]['penalties'] for comp in winners)
        winners = [comp for comp in winners if scores[comp]['penalties'] == min_penalties]
        
        if len(winners) == 1:
            return winners[0]
        
        # Tiebreaker: more advantages
        max_advantages = max(scores[comp]['advantages'] for comp in winners)
        winners = [comp for comp in winners if scores[comp]['advantages'] == max_advantages]
        
        return winners[0] if len(winners) == 1 else 'Draw'
    
    def _generate_match_statistics(self) -> Dict:
        """Generate match statistics"""
        try:
            stats = {
                'total_duration': time.time() - self.start_time if self.start_time else 0,
                'active_duration': (time.time() - self.start_time - self.total_pause_duration) if self.start_time else 0,
                'pause_count': len(self.pause_times),
                'total_pause_time': self.total_pause_duration,
                'events_per_minute': len(self.event_log) / ((time.time() - self.start_time) / 60) if self.start_time else 0,
                'score_changes_per_minute': len(self.score_log) / ((time.time() - self.start_time) / 60) if self.start_time else 0,
                'event_types': {},
                'competitor_activity': {}
            }
            
            # Count event types
            for event in self.event_log:
                event_type = event['event_type']
                stats['event_types'][event_type] = stats['event_types'].get(event_type, 0) + 1
            
            # Count competitor activity
            for score in self.score_log:
                competitor = score['competitor']
                if competitor not in stats['competitor_activity']:
                    stats['competitor_activity'][competitor] = {'scores': 0, 'total_points': 0}
                stats['competitor_activity'][competitor]['scores'] += 1
                stats['competitor_activity'][competitor]['total_points'] += score['points']
            
            return stats
            
        except Exception as e:
            logging.error(f"Error generating statistics: {e}")
            return {}
    
    def _generate_thumbnail(self):
        """Generate thumbnail from video"""
        try:
            video_path = os.path.join(self.storage_path, 'videos', f'{self.current_match_id}.mp4')
            thumbnail_path = os.path.join(self.storage_path, 'thumbnails', f'{self.current_match_id}.jpg')
            
            if os.path.exists(video_path):
                cap = cv2.VideoCapture(video_path)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                # Get frame from middle of video
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
                ret, frame = cap.read()
                
                if ret:
                    # Resize to thumbnail size
                    thumbnail = cv2.resize(frame, (320, 180))
                    cv2.imwrite(thumbnail_path, thumbnail)
                
                cap.release()
                
        except Exception as e:
            logging.error(f"Error generating thumbnail: {e}")
    
    def _save_match_to_database(self, match_data: Dict):
        """Save match to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    INSERT OR REPLACE INTO matches 
                    (id, title, date, duration, competitor1_name, competitor1_belt, competitor1_team,
                     competitor2_name, competitor2_belt, competitor2_team, division, weight_class,
                     final_score, winner, finish_type, video_path, data_path, thumbnail_path,
                     created_at, file_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    match_data['id'],
                    match_data['title'],
                    match_data['date'],
                    match_data.get('duration', 0),
                    match_data.get('competitors', {}).get('competitor1', {}).get('name', ''),
                    match_data.get('competitors', {}).get('competitor1', {}).get('belt', ''),
                    match_data.get('competitors', {}).get('competitor1', {}).get('team', ''),
                    match_data.get('competitors', {}).get('competitor2', {}).get('name', ''),
                    match_data.get('competitors', {}).get('competitor2', {}).get('belt', ''),
                    match_data.get('competitors', {}).get('competitor2', {}).get('team', ''),
                    match_data.get('division', ''),
                    match_data.get('weight_class', ''),
                    json.dumps(match_data.get('final_scores', {})),
                    match_data.get('winner', ''),
                    match_data.get('finish_type', 'Time'),
                    match_data.get('video_path', ''),
                    match_data.get('data_path', ''),
                    match_data.get('thumbnail_path', ''),
                    datetime.now().isoformat(),
                    match_data.get('file_size', 0)
                ))
                
        except Exception as e:
            logging.error(f"Error saving match to database: {e}")
    
    def _get_match_time(self) -> str:
        """Get formatted match time"""
        if not self.start_time:
            return "00:00"
            
        elapsed = time.time() - self.start_time - self.total_pause_duration
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        return f"{minutes:02d}:{seconds:02d}"
    
    def get_match_list(self) -> List[Dict]:
        """Get list of recorded matches"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute('''
                    SELECT * FROM matches ORDER BY created_at DESC
                ''')
                
                columns = [description[0] for description in cursor.description]
                matches = []
                
                for row in cursor.fetchall():
                    match_dict = dict(zip(columns, row))
                    match_dict['final_score'] = json.loads(match_dict['final_score']) if match_dict['final_score'] else {}
                    matches.append(match_dict)
                
                return matches
                
        except Exception as e:
            logging.error(f"Error getting match list: {e}")
            return []
    
    def get_match_data(self, match_id: str) -> Dict:
        """Get detailed match data"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute('''
                    SELECT * FROM matches WHERE id = ?
                ''', (match_id,))
                
                row = cursor.fetchone()
                if not row:
                    return {}
                
                columns = [description[0] for description in cursor.description]
                match_data = dict(zip(columns, row))
                
                # Load detailed data from JSON file
                if match_data['data_path'] and os.path.exists(match_data['data_path']):
                    with open(match_data['data_path'], 'r') as f:
                        detailed_data = json.load(f)
                        match_data.update(detailed_data)
                
                return match_data
                
        except Exception as e:
            logging.error(f"Error getting match data: {e}")
            return {}
    
    def delete_match(self, match_id: str) -> bool:
        """Delete a recorded match"""
        try:
            match_data = self.get_match_data(match_id)
            if not match_data:
                return False
            
            # Delete files
            for file_path in [match_data.get('video_path'), match_data.get('data_path'), match_data.get('thumbnail_path')]:
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)
            
            # Delete from database
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('DELETE FROM matches WHERE id = ?', (match_id,))
                conn.execute('DELETE FROM match_events WHERE match_id = ?', (match_id,))
                conn.execute('DELETE FROM score_changes WHERE match_id = ?', (match_id,))
            
            return True
            
        except Exception as e:
            logging.error(f"Error deleting match: {e}")
            return False


class MatchPlayer:
    """Match replay system"""
    
    def __init__(self, recorder: MatchRecorder):
        self.recorder = recorder
        self.current_match = None
        self.video_capture = None
        self.playing = False
        self.current_frame = 0
        self.playback_speed = 1.0
        
    def load_match(self, match_id: str) -> bool:
        """Load match for replay"""
        try:
            self.current_match = self.recorder.get_match_data(match_id)
            if not self.current_match:
                return False
            
            video_path = self.current_match.get('video_path')
            if not video_path or not os.path.exists(video_path):
                return False
            
            self.video_capture = cv2.VideoCapture(video_path)
            return self.video_capture.isOpened()
            
        except Exception as e:
            logging.error(f"Error loading match: {e}")
            return False
    
    def play(self):
        """Start playback"""
        self.playing = True
    
    def pause(self):
        """Pause playback"""
        self.playing = False
    
    def stop(self):
        """Stop playback"""
        self.playing = False
        self.current_frame = 0
        if self.video_capture:
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def seek(self, frame_number: int):
        """Seek to specific frame"""
        if self.video_capture:
            self.current_frame = frame_number
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    
    def set_speed(self, speed: float):
        """Set playback speed"""
        self.playback_speed = max(0.1, min(4.0, speed))
    
    def get_next_frame(self) -> Optional[np.ndarray]:
        """Get next frame for playback"""
        if not self.playing or not self.video_capture:
            return None
        
        ret, frame = self.video_capture.read()
        if ret:
            self.current_frame += 1
            return frame
        return None
    
    def get_match_info(self) -> Dict:
        """Get current match information"""
        return self.current_match or {}
    
    def get_events_at_time(self, timestamp: float) -> List[Dict]:
        """Get events that occurred at specific timestamp"""
        if not self.current_match:
            return []
        
        events = []
        for event in self.current_match.get('event_log', []):
            if abs(event['timestamp'] - timestamp) < 1.0:  # Within 1 second
                events.append(event)
        
        return events


def main():
    """Test match recording system"""
    recorder = MatchRecorder()
    
    # Test match info
    match_info = {
        'title': 'Test BJJ Match',
        'competitors': {
            'competitor1': {'name': 'John Doe', 'belt': 'Brown', 'team': 'Team A'},
            'competitor2': {'name': 'Jane Smith', 'belt': 'Purple', 'team': 'Team B'}
        },
        'division': 'Adult',
        'weight_class': 'Middleweight',
        'tournament': 'Test Tournament'
    }
    
    try:
        print("Starting match recording test...")
        
        # Start recording
        match_id = recorder.start_recording(match_info)
        if not match_id:
            print("❌ Failed to start recording")
            return
        
        # Simulate some match events
        time.sleep(2)
        recorder.record_score_change('John Doe', 'takedown', 2, 0.9)
        
        time.sleep(3)
        recorder.record_event('position_change', 'Guard pass attempt')
        
        time.sleep(2)
        recorder.record_score_change('Jane Smith', 'sweep', 2, 0.85)
        
        # Test pause/resume
        time.sleep(1)
        recorder.pause_recording()
        print("Recording paused...")
        time.sleep(2)
        recorder.resume_recording()
        print("Recording resumed...")
        
        time.sleep(3)
        recorder.record_score_change('John Doe', 'guard_pass', 3, 0.8)
        
        time.sleep(2)
        
        # Stop recording
        match_summary = recorder.stop_recording()
        print(f"\n✅ Recording completed!")
        print(f"Match ID: {match_summary.get('id')}")
        print(f"Duration: {match_summary.get('duration', 0)/60:.1f} minutes")
        print(f"Winner: {match_summary.get('winner', 'Unknown')}")
        
        # Test match list
        matches = recorder.get_match_list()
        print(f"\nTotal recorded matches: {len(matches)}")
        
        # Test match player
        player = MatchPlayer(recorder)
        if player.load_match(match_id):
            print("✅ Match loaded successfully for replay")
        else:
            print("❌ Failed to load match for replay")
            
    except KeyboardInterrupt:
        print("\nStopping recording...")
        recorder.stop_recording()

if __name__ == "__main__":
    main()