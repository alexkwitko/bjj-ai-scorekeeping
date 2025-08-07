#!/usr/bin/env python3
"""
Submission Duration Timing Tracker
Tracks and analyzes timing patterns of submission attempts and completions
"""

import time
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
import json
import logging
from datetime import datetime, timedelta
import numpy as np
import statistics

class TimingPhase(Enum):
    ENTRY = "entry"
    SETUP = "setup" 
    CONTROL = "control"
    PRESSURE_APPLICATION = "pressure_application"
    SUBMISSION = "submission"
    COMPLETION = "completion"
    ESCAPE = "escape"

class TimingEventType(Enum):
    PHASE_START = "phase_start"
    PHASE_END = "phase_end"
    DURATION_MILESTONE = "duration_milestone"
    PRESSURE_INCREASE = "pressure_increase"
    DEFENSIVE_RESPONSE = "defensive_response"
    TAP_DETECTED = "tap_detected"
    ESCAPE_ATTEMPT = "escape_attempt"

@dataclass
class TimingEvent:
    timestamp: float
    event_type: TimingEventType
    phase: TimingPhase
    submission_id: str
    confidence: float
    additional_data: Dict[str, Any] = field(default_factory=dict)

@dataclass
class SubmissionTimeline:
    submission_id: str
    technique_name: str
    fighter_id: str
    start_time: float
    end_time: Optional[float] = None
    total_duration: float = 0.0
    phase_durations: Dict[TimingPhase, float] = field(default_factory=dict)
    timing_events: List[TimingEvent] = field(default_factory=list)
    success: Optional[bool] = None
    escape_attempts: int = 0
    pressure_peaks: List[float] = field(default_factory=list)

@dataclass  
class TimingStatistics:
    technique_name: str
    total_attempts: int
    successful_attempts: int
    average_duration: float
    median_duration: float
    fastest_completion: float
    slowest_completion: float
    success_rate: float
    phase_statistics: Dict[TimingPhase, Dict[str, float]] = field(default_factory=dict)
    common_escape_points: List[Tuple[TimingPhase, float]] = field(default_factory=list)

class SubmissionTimingTracker:
    """Advanced submission timing analysis and tracking system"""
    
    def __init__(self):
        # Active submission tracking
        self.active_submissions = {}  # submission_id -> SubmissionTimeline
        self.completed_submissions = deque(maxlen=1000)
        
        # Timing analysis data
        self.technique_statistics = {}  # technique_name -> TimingStatistics
        self.timing_patterns = defaultdict(list)
        
        # Phase detection parameters
        self.phase_thresholds = {
            TimingPhase.SETUP: 1.0,  # Setup phase minimum duration
            TimingPhase.CONTROL: 0.5,  # Control establishment
            TimingPhase.PRESSURE_APPLICATION: 2.0,  # Pressure application phase
            TimingPhase.SUBMISSION: 0.3  # Final submission phase
        }
        
        # Performance metrics
        self.total_submissions_tracked = 0
        self.total_timing_events = 0
        
        # Threading for real-time analysis
        self.analysis_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def start_submission_tracking(self, submission_event, technique_name: str = None) -> str:
        """Start tracking a new submission attempt"""
        submission_id = f"{submission_event.fighter_id}_{submission_event.category.value}_{submission_event.timestamp}"
        
        with self.analysis_lock:
            # Create new timeline
            timeline = SubmissionTimeline(
                submission_id=submission_id,
                technique_name=technique_name or submission_event.category.value,
                fighter_id=submission_event.fighter_id,
                start_time=submission_event.timestamp
            )
            
            # Add initial event
            initial_event = TimingEvent(
                timestamp=submission_event.timestamp,
                event_type=TimingEventType.PHASE_START,
                phase=TimingPhase.ENTRY,
                submission_id=submission_id,
                confidence=submission_event.confidence
            )
            timeline.timing_events.append(initial_event)
            
            # Store active submission
            self.active_submissions[submission_id] = timeline
            self.total_submissions_tracked += 1
            
            self.logger.info(f"Started tracking submission: {submission_id}")
            
        return submission_id
    
    def update_submission_phase(self, submission_id: str, new_phase: TimingPhase, confidence: float = 1.0, additional_data: Dict[str, Any] = None):
        """Update the current phase of a submission"""
        with self.analysis_lock:
            if submission_id not in self.active_submissions:
                return False
            
            timeline = self.active_submissions[submission_id]
            current_time = time.time()
            
            # End previous phase if there was one
            if timeline.timing_events:
                last_event = timeline.timing_events[-1]
                if last_event.phase != new_phase:
                    # End previous phase
                    end_event = TimingEvent(
                        timestamp=current_time,
                        event_type=TimingEventType.PHASE_END,
                        phase=last_event.phase,
                        submission_id=submission_id,
                        confidence=confidence
                    )
                    timeline.timing_events.append(end_event)
                    
                    # Calculate phase duration
                    phase_duration = current_time - last_event.timestamp
                    timeline.phase_durations[last_event.phase] = phase_duration
            
            # Start new phase
            start_event = TimingEvent(
                timestamp=current_time,
                event_type=TimingEventType.PHASE_START,
                phase=new_phase,
                submission_id=submission_id,
                confidence=confidence,
                additional_data=additional_data or {}
            )
            timeline.timing_events.append(start_event)
            self.total_timing_events += 1
            
            self.logger.debug(f"Updated submission {submission_id} to phase {new_phase.value}")
            
        return True
    
    def record_timing_event(self, submission_id: str, event_type: TimingEventType, confidence: float = 1.0, additional_data: Dict[str, Any] = None):
        """Record a specific timing event"""
        with self.analysis_lock:
            if submission_id not in self.active_submissions:
                return False
            
            timeline = self.active_submissions[submission_id]
            current_time = time.time()
            
            # Determine current phase from last event
            current_phase = TimingPhase.ENTRY
            if timeline.timing_events:
                for event in reversed(timeline.timing_events):
                    if event.event_type == TimingEventType.PHASE_START:
                        current_phase = event.phase
                        break
            
            # Create timing event
            timing_event = TimingEvent(
                timestamp=current_time,
                event_type=event_type,
                phase=current_phase,
                submission_id=submission_id,
                confidence=confidence,
                additional_data=additional_data or {}
            )
            
            timeline.timing_events.append(timing_event)
            self.total_timing_events += 1
            
            # Handle specific event types
            if event_type == TimingEventType.TAP_DETECTED:
                self._handle_tap_detected(timeline, timing_event)
            elif event_type == TimingEventType.ESCAPE_ATTEMPT:
                self._handle_escape_attempt(timeline, timing_event)
            elif event_type == TimingEventType.PRESSURE_INCREASE:
                self._handle_pressure_increase(timeline, timing_event)
            
            self.logger.debug(f"Recorded {event_type.value} for submission {submission_id}")
            
        return True
    
    def complete_submission(self, submission_id: str, success: bool, completion_reason: str = ""):
        """Complete tracking of a submission"""
        with self.analysis_lock:
            if submission_id not in self.active_submissions:
                return False
            
            timeline = self.active_submissions[submission_id]
            current_time = time.time()
            
            # Set completion data
            timeline.end_time = current_time
            timeline.total_duration = current_time - timeline.start_time
            timeline.success = success
            
            # Add completion event
            completion_event = TimingEvent(
                timestamp=current_time,
                event_type=TimingEventType.PHASE_END,
                phase=TimingPhase.COMPLETION if success else TimingPhase.ESCAPE,
                submission_id=submission_id,
                confidence=1.0,
                additional_data={'completion_reason': completion_reason}
            )
            timeline.timing_events.append(completion_event)
            
            # Move to completed submissions
            self.completed_submissions.append(timeline)
            del self.active_submissions[submission_id]
            
            # Update statistics
            self._update_technique_statistics(timeline)
            
            self.logger.info(f"Completed submission tracking: {submission_id} ({'success' if success else 'failed'}) in {timeline.total_duration:.2f}s")
            
        return True
    
    def _handle_tap_detected(self, timeline: SubmissionTimeline, event: TimingEvent):
        """Handle tap detection event"""
        # Mark as successful submission
        timeline.success = True
        
        # Record tap timing relative to phase
        tap_timing_data = {
            'phase_when_tapped': event.phase.value,
            'time_since_phase_start': self._time_since_phase_start(timeline, event.phase),
            'total_duration_at_tap': event.timestamp - timeline.start_time
        }
        event.additional_data.update(tap_timing_data)
    
    def _handle_escape_attempt(self, timeline: SubmissionTimeline, event: TimingEvent):
        """Handle escape attempt event"""
        timeline.escape_attempts += 1
        
        # Record escape timing data
        escape_timing_data = {
            'escape_number': timeline.escape_attempts,
            'phase_during_escape': event.phase.value,
            'time_since_phase_start': self._time_since_phase_start(timeline, event.phase),
            'total_duration_at_escape': event.timestamp - timeline.start_time
        }
        event.additional_data.update(escape_timing_data)
    
    def _handle_pressure_increase(self, timeline: SubmissionTimeline, event: TimingEvent):
        """Handle pressure increase event"""
        pressure_level = event.additional_data.get('pressure_level', 0.0)
        timeline.pressure_peaks.append(pressure_level)
        
        # Record pressure timing data
        pressure_timing_data = {
            'phase_during_pressure': event.phase.value,
            'time_since_phase_start': self._time_since_phase_start(timeline, event.phase),
            'pressure_sequence_number': len(timeline.pressure_peaks)
        }
        event.additional_data.update(pressure_timing_data)
    
    def _time_since_phase_start(self, timeline: SubmissionTimeline, phase: TimingPhase) -> float:
        """Calculate time since a specific phase started"""
        for event in reversed(timeline.timing_events):
            if event.event_type == TimingEventType.PHASE_START and event.phase == phase:
                return time.time() - event.timestamp
        return 0.0
    
    def _update_technique_statistics(self, timeline: SubmissionTimeline):
        """Update statistics for a technique based on completed timeline"""
        technique_name = timeline.technique_name
        
        if technique_name not in self.technique_statistics:
            self.technique_statistics[technique_name] = TimingStatistics(
                technique_name=technique_name,
                total_attempts=0,
                successful_attempts=0,
                average_duration=0.0,
                median_duration=0.0,
                fastest_completion=float('inf'),
                slowest_completion=0.0,
                success_rate=0.0
            )
        
        stats = self.technique_statistics[technique_name]
        
        # Update basic statistics
        stats.total_attempts += 1
        if timeline.success:
            stats.successful_attempts += 1
        
        # Update duration statistics
        durations = []
        for completed in self.completed_submissions:
            if completed.technique_name == technique_name and completed.total_duration > 0:
                durations.append(completed.total_duration)
        
        if durations:
            stats.average_duration = statistics.mean(durations)
            stats.median_duration = statistics.median(durations)
            stats.fastest_completion = min(durations)
            stats.slowest_completion = max(durations)
        
        stats.success_rate = (stats.successful_attempts / stats.total_attempts) * 100
        
        # Update phase statistics
        self._update_phase_statistics(stats, timeline)
    
    def _update_phase_statistics(self, stats: TimingStatistics, timeline: SubmissionTimeline):
        """Update phase-specific statistics"""
        for phase, duration in timeline.phase_durations.items():
            if phase not in stats.phase_statistics:
                stats.phase_statistics[phase] = {
                    'average_duration': 0.0,
                    'min_duration': float('inf'),
                    'max_duration': 0.0,
                    'success_rate_from_phase': 0.0
                }
            
            # Collect all durations for this phase and technique
            phase_durations = []
            phase_successes = 0
            phase_attempts = 0
            
            for completed in self.completed_submissions:
                if (completed.technique_name == timeline.technique_name and 
                    phase in completed.phase_durations):
                    phase_durations.append(completed.phase_durations[phase])
                    phase_attempts += 1
                    if completed.success:
                        phase_successes += 1
            
            if phase_durations:
                phase_stats = stats.phase_statistics[phase]
                phase_stats['average_duration'] = statistics.mean(phase_durations)
                phase_stats['min_duration'] = min(phase_durations)
                phase_stats['max_duration'] = max(phase_durations)
                phase_stats['success_rate_from_phase'] = (phase_successes / phase_attempts) * 100 if phase_attempts > 0 else 0
    
    def analyze_timing_patterns(self, technique_name: str = None) -> Dict[str, Any]:
        """Analyze timing patterns for techniques"""
        with self.analysis_lock:
            patterns = {}
            
            # Filter submissions by technique if specified
            submissions_to_analyze = self.completed_submissions
            if technique_name:
                submissions_to_analyze = [s for s in self.completed_submissions if s.technique_name == technique_name]
            
            if not submissions_to_analyze:
                return patterns
            
            # Analyze success patterns
            successful_submissions = [s for s in submissions_to_analyze if s.success]
            failed_submissions = [s for s in submissions_to_analyze if not s.success]
            
            patterns['success_analysis'] = {
                'total_submissions': len(submissions_to_analyze),
                'successful_count': len(successful_submissions),
                'failed_count': len(failed_submissions),
                'success_rate': len(successful_submissions) / len(submissions_to_analyze) * 100
            }
            
            # Analyze duration patterns
            if successful_submissions:
                success_durations = [s.total_duration for s in successful_submissions]
                patterns['successful_duration_patterns'] = {
                    'average': statistics.mean(success_durations),
                    'median': statistics.median(success_durations),
                    'fastest': min(success_durations),
                    'slowest': max(success_durations),
                    'standard_deviation': statistics.stdev(success_durations) if len(success_durations) > 1 else 0
                }
            
            if failed_submissions:
                failed_durations = [s.total_duration for s in failed_submissions]
                patterns['failed_duration_patterns'] = {
                    'average': statistics.mean(failed_durations),
                    'median': statistics.median(failed_durations),
                    'shortest': min(failed_durations),
                    'longest': max(failed_durations),
                    'standard_deviation': statistics.stdev(failed_durations) if len(failed_durations) > 1 else 0
                }
            
            # Analyze escape patterns
            escape_patterns = defaultdict(list)
            for submission in submissions_to_analyze:
                for event in submission.timing_events:
                    if event.event_type == TimingEventType.ESCAPE_ATTEMPT:
                        escape_time = event.timestamp - submission.start_time
                        escape_patterns[event.phase].append(escape_time)
            
            patterns['escape_patterns'] = {}
            for phase, escape_times in escape_patterns.items():
                patterns['escape_patterns'][phase.value] = {
                    'count': len(escape_times),
                    'average_time': statistics.mean(escape_times),
                    'earliest': min(escape_times),
                    'latest': max(escape_times)
                }
            
            # Analyze pressure application patterns
            pressure_patterns = []
            for submission in successful_submissions:
                pressure_events = [e for e in submission.timing_events if e.event_type == TimingEventType.PRESSURE_INCREASE]
                if pressure_events:
                    pressure_patterns.append({
                        'pressure_applications': len(pressure_events),
                        'time_to_first_pressure': pressure_events[0].timestamp - submission.start_time,
                        'total_duration': submission.total_duration
                    })
            
            if pressure_patterns:
                patterns['pressure_patterns'] = {
                    'average_pressure_applications': statistics.mean([p['pressure_applications'] for p in pressure_patterns]),
                    'average_time_to_first_pressure': statistics.mean([p['time_to_first_pressure'] for p in pressure_patterns]),
                    'correlation_with_success': self._calculate_pressure_success_correlation(pressure_patterns)
                }
            
            return patterns
    
    def _calculate_pressure_success_correlation(self, pressure_patterns: List[Dict]) -> float:
        """Calculate correlation between pressure applications and success"""
        # Simplified correlation calculation
        if len(pressure_patterns) < 2:
            return 0.0
        
        pressure_counts = [p['pressure_applications'] for p in pressure_patterns]
        durations = [p['total_duration'] for p in pressure_patterns]
        
        try:
            correlation = np.corrcoef(pressure_counts, durations)[0, 1]
            return correlation if not np.isnan(correlation) else 0.0
        except:
            return 0.0
    
    def get_active_submission_timings(self) -> Dict[str, Dict[str, Any]]:
        """Get current timing information for active submissions"""
        with self.analysis_lock:
            active_timings = {}
            current_time = time.time()
            
            for submission_id, timeline in self.active_submissions.items():
                # Calculate current duration
                current_duration = current_time - timeline.start_time
                
                # Get current phase
                current_phase = TimingPhase.ENTRY
                phase_start_time = timeline.start_time
                
                for event in reversed(timeline.timing_events):
                    if event.event_type == TimingEventType.PHASE_START:
                        current_phase = event.phase
                        phase_start_time = event.timestamp
                        break
                
                phase_duration = current_time - phase_start_time
                
                active_timings[submission_id] = {
                    'technique_name': timeline.technique_name,
                    'fighter_id': timeline.fighter_id,
                    'current_duration': current_duration,
                    'current_phase': current_phase.value,
                    'phase_duration': phase_duration,
                    'escape_attempts': timeline.escape_attempts,
                    'pressure_peaks': len(timeline.pressure_peaks),
                    'timing_events_count': len(timeline.timing_events)
                }
            
            return active_timings
    
    def get_technique_statistics(self, technique_name: str = None) -> Dict[str, Any]:
        """Get timing statistics for techniques"""
        with self.analysis_lock:
            if technique_name and technique_name in self.technique_statistics:
                stats = self.technique_statistics[technique_name]
                return {
                    'technique_name': stats.technique_name,
                    'total_attempts': stats.total_attempts,
                    'successful_attempts': stats.successful_attempts,
                    'success_rate': stats.success_rate,
                    'average_duration': stats.average_duration,
                    'median_duration': stats.median_duration,
                    'fastest_completion': stats.fastest_completion if stats.fastest_completion != float('inf') else 0,
                    'slowest_completion': stats.slowest_completion,
                    'phase_statistics': {phase.value: phase_stats for phase, phase_stats in stats.phase_statistics.items()}
                }
            else:
                # Return all technique statistics
                all_stats = {}
                for name, stats in self.technique_statistics.items():
                    all_stats[name] = {
                        'total_attempts': stats.total_attempts,
                        'successful_attempts': stats.successful_attempts,
                        'success_rate': stats.success_rate,
                        'average_duration': stats.average_duration,
                        'median_duration': stats.median_duration
                    }
                return all_stats
    
    def get_timing_summary(self) -> Dict[str, Any]:
        """Get overall timing system summary"""
        with self.analysis_lock:
            return {
                'total_submissions_tracked': self.total_submissions_tracked,
                'active_submissions': len(self.active_submissions),
                'completed_submissions': len(self.completed_submissions),
                'total_timing_events': self.total_timing_events,
                'techniques_analyzed': len(self.technique_statistics),
                'average_submission_duration': self._calculate_overall_average_duration(),
                'most_common_technique': self._get_most_common_technique()
            }
    
    def _calculate_overall_average_duration(self) -> float:
        """Calculate overall average submission duration"""
        if not self.completed_submissions:
            return 0.0
        
        durations = [s.total_duration for s in self.completed_submissions if s.total_duration > 0]
        return statistics.mean(durations) if durations else 0.0
    
    def _get_most_common_technique(self) -> str:
        """Get the most commonly attempted technique"""
        if not self.technique_statistics:
            return "None"
        
        return max(self.technique_statistics.items(), key=lambda x: x[1].total_attempts)[0]

# Global timing tracker instance
timing_tracker = SubmissionTimingTracker()

def initialize_submission_timing() -> SubmissionTimingTracker:
    """Initialize the submission timing system"""
    global timing_tracker
    timing_tracker = SubmissionTimingTracker()
    return timing_tracker