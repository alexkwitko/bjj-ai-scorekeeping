#!/usr/bin/env python3
"""
Match Analytics System
Advanced analytics and insights for individual matches and match patterns
"""

import time
import threading
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
import json
import logging
from datetime import datetime, timedelta
import numpy as np
import statistics

class MatchPhase(Enum):
    STANDUP = "standup"
    GUARD = "guard"
    TOP_POSITION = "top_position"
    SUBMISSION_ATTEMPT = "submission_attempt"
    SCRAMBLE = "scramble"
    REFEREE_BREAK = "referee_break"

class ActionType(Enum):
    TAKEDOWN = "takedown"
    SWEEP = "sweep"
    GUARD_PASS = "guard_pass"
    SUBMISSION_ATTEMPT = "submission_attempt"
    ESCAPE = "escape"
    ADVANTAGE = "advantage"
    PENALTY = "penalty"
    POINTS = "points"

class MatchIntensity(Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    EXPLOSIVE = "explosive"

@dataclass
class MatchEvent:
    timestamp: float
    event_type: ActionType
    phase: MatchPhase
    fighter_id: str
    points_awarded: int = 0
    technical_details: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    referee_confirmed: bool = False

@dataclass
class PhaseStatistics:
    phase: MatchPhase
    total_duration: float
    fighter_dominance: Dict[str, float]  # fighter_id -> seconds of dominance
    action_count: int
    transition_count: int
    intensity_level: MatchIntensity

@dataclass
class FighterMatchPerformance:
    fighter_id: str
    total_points: int
    total_advantages: int
    total_penalties: int
    submission_attempts: int
    successful_submissions: int
    takedowns: int
    sweeps: int
    guard_passes: int
    escapes: int
    dominant_time: float  # Seconds in dominant positions
    control_time: Dict[str, float]  # position -> seconds
    activity_score: float  # How active/aggressive
    technical_score: float  # Technical proficiency
    endurance_score: float  # Performance over time

@dataclass
class MatchFlow:
    momentum_changes: List[Tuple[float, str]]  # (timestamp, fighter_id)
    pace_variations: List[Tuple[float, float]]  # (timestamp, intensity)
    critical_moments: List[Tuple[float, str, str]]  # (timestamp, event, description)
    turning_points: List[Tuple[float, str, str]]  # (timestamp, fighter_id, reason)

@dataclass
class MatchAnalytics:
    match_id: str
    fighter_performances: Dict[str, FighterMatchPerformance]
    phase_statistics: List[PhaseStatistics]
    match_flow: MatchFlow
    total_duration: float
    winner: Optional[str]
    win_method: Optional[str]
    competitiveness_score: float  # How close/competitive the match was
    entertainment_value: float   # How exciting for spectators
    technical_level: float       # Overall technical level
    final_score: Dict[str, int]  # fighter_id -> total points
    key_insights: List[str]
    created_at: float = field(default_factory=time.time)

class MatchAnalyzer:
    """Advanced match analytics and insights system"""
    
    def __init__(self):
        # Match data storage
        self.active_matches = {}  # match_id -> current match data
        self.completed_matches = {}  # match_id -> MatchAnalytics
        
        # Real-time tracking
        self.match_events = defaultdict(list)  # match_id -> List[MatchEvent]
        self.phase_tracking = defaultdict(dict)  # match_id -> current phase data
        
        # Analysis parameters
        self.phase_transition_threshold = 5.0  # seconds
        self.momentum_change_threshold = 4     # point difference
        self.intensity_calculation_window = 30 # seconds
        
        # Performance metrics
        self.total_matches_analyzed = 0
        self.analysis_cache = {}
        self.cache_expiry = {}
        self.cache_ttl = 600  # 10 minutes
        
        # Threading
        self.analytics_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def start_match_analysis(self, match_id: str, fighter_ids: List[str], match_context: Dict[str, Any] = None) -> bool:
        """Start analyzing a new match"""
        try:
            with self.analytics_lock:
                if match_id in self.active_matches:
                    self.logger.warning(f"Match {match_id} already being analyzed")
                    return False
                
                # Initialize match tracking
                self.active_matches[match_id] = {
                    'start_time': time.time(),
                    'fighter_ids': fighter_ids,
                    'context': match_context or {},
                    'current_phase': MatchPhase.STANDUP,
                    'phase_start_time': time.time(),
                    'last_activity': time.time()
                }
                
                # Initialize fighter performances
                for fighter_id in fighter_ids:
                    self.active_matches[match_id][f'performance_{fighter_id}'] = FighterMatchPerformance(
                        fighter_id=fighter_id,
                        total_points=0,
                        total_advantages=0,
                        total_penalties=0,
                        submission_attempts=0,
                        successful_submissions=0,
                        takedowns=0,
                        sweeps=0,
                        guard_passes=0,
                        escapes=0,
                        dominant_time=0.0,
                        control_time={},
                        activity_score=0.0,
                        technical_score=0.0,
                        endurance_score=0.0
                    )
                
                # Initialize match flow
                self.active_matches[match_id]['match_flow'] = MatchFlow(
                    momentum_changes=[],
                    pace_variations=[],
                    critical_moments=[],
                    turning_points=[]
                )
                
                self.match_events[match_id] = []
                
                self.logger.info(f"Started match analysis: {match_id}")
                return True
                
        except Exception as e:
            self.logger.error(f"Error starting match analysis: {e}")
            return False
    
    def record_match_event(self, match_id: str, event_data: Dict[str, Any]) -> bool:
        """Record an event that occurred during the match"""
        try:
            with self.analytics_lock:
                if match_id not in self.active_matches:
                    self.logger.warning(f"Match {match_id} not being analyzed")
                    return False
                
                # Create match event
                event = MatchEvent(
                    timestamp=event_data.get('timestamp', time.time()),
                    event_type=ActionType(event_data.get('event_type', 'points')),
                    phase=MatchPhase(event_data.get('phase', self.active_matches[match_id]['current_phase'].value)),
                    fighter_id=event_data['fighter_id'],
                    points_awarded=event_data.get('points_awarded', 0),
                    technical_details=event_data.get('technical_details', {}),
                    confidence=event_data.get('confidence', 1.0),
                    referee_confirmed=event_data.get('referee_confirmed', False)
                )
                
                # Store event
                self.match_events[match_id].append(event)
                
                # Update match data
                self._update_match_from_event(match_id, event)
                
                # Check for phase transitions
                self._check_phase_transition(match_id, event)
                
                # Update momentum and flow
                self._update_match_flow(match_id, event)
                
                # Update real-time statistics
                self._update_realtime_stats(match_id, event)
                
                return True
                
        except Exception as e:
            self.logger.error(f"Error recording match event: {e}")
            return False
    
    def end_match_analysis(self, match_id: str, result_data: Dict[str, Any]) -> MatchAnalytics:
        """End match analysis and generate comprehensive analytics"""
        try:
            with self.analytics_lock:
                if match_id not in self.active_matches:
                    raise ValueError(f"Match {match_id} not found")
                
                match_data = self.active_matches[match_id]
                end_time = time.time()
                total_duration = end_time - match_data['start_time']
                
                # Generate final analytics
                analytics = self._generate_match_analytics(match_id, total_duration, result_data)
                
                # Store completed match
                self.completed_matches[match_id] = analytics
                
                # Clean up active match
                del self.active_matches[match_id]
                
                # Update counters
                self.total_matches_analyzed += 1
                
                self.logger.info(f"Completed match analysis: {match_id}")
                return analytics
                
        except Exception as e:
            self.logger.error(f"Error ending match analysis: {e}")
            # Return basic analytics on error
            return MatchAnalytics(
                match_id=match_id,
                fighter_performances={},
                phase_statistics=[],
                match_flow=MatchFlow([], [], [], []),
                total_duration=0.0,
                winner=None,
                win_method=None,
                competitiveness_score=0.0,
                entertainment_value=0.0,
                technical_level=0.0,
                final_score={},
                key_insights=[]
            )
    
    def get_match_analytics(self, match_id: str) -> Optional[MatchAnalytics]:
        """Get analytics for a completed match"""
        return self.completed_matches.get(match_id)
    
    def get_realtime_match_stats(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Get real-time statistics for an active match"""
        try:
            with self.analytics_lock:
                if match_id not in self.active_matches:
                    return None
                
                match_data = self.active_matches[match_id]
                current_time = time.time()
                
                # Calculate current duration
                duration = current_time - match_data['start_time']
                
                # Get fighter performances
                fighter_stats = {}
                for fighter_id in match_data['fighter_ids']:
                    perf_key = f'performance_{fighter_id}'
                    if perf_key in match_data:
                        performance = match_data[perf_key]
                        fighter_stats[fighter_id] = {
                            'points': performance.total_points,
                            'advantages': performance.total_advantages,
                            'penalties': performance.total_penalties,
                            'submissions': performance.submission_attempts,
                            'activity_score': performance.activity_score,
                            'dominant_time': performance.dominant_time
                        }
                
                # Calculate current momentum
                momentum = self._calculate_current_momentum(match_id)
                
                return {
                    'match_id': match_id,
                    'duration': duration,
                    'current_phase': match_data['current_phase'].value,
                    'fighter_stats': fighter_stats,
                    'momentum': momentum,
                    'total_events': len(self.match_events.get(match_id, [])),
                    'last_activity': current_time - match_data['last_activity']
                }
                
        except Exception as e:
            self.logger.error(f"Error getting realtime stats: {e}")
            return None
    
    def _update_match_from_event(self, match_id: str, event: MatchEvent):
        """Update match data based on an event"""
        match_data = self.active_matches[match_id]
        fighter_id = event.fighter_id
        perf_key = f'performance_{fighter_id}'
        
        if perf_key not in match_data:
            return
        
        performance = match_data[perf_key]
        
        # Update based on event type
        if event.event_type == ActionType.POINTS:
            performance.total_points += event.points_awarded
        elif event.event_type == ActionType.ADVANTAGE:
            performance.total_advantages += 1
        elif event.event_type == ActionType.PENALTY:
            performance.total_penalties += 1
        elif event.event_type == ActionType.SUBMISSION_ATTEMPT:
            performance.submission_attempts += 1
            if event.technical_details.get('successful', False):
                performance.successful_submissions += 1
        elif event.event_type == ActionType.TAKEDOWN:
            performance.takedowns += 1
        elif event.event_type == ActionType.SWEEP:
            performance.sweeps += 1
        elif event.event_type == ActionType.GUARD_PASS:
            performance.guard_passes += 1
        elif event.event_type == ActionType.ESCAPE:
            performance.escapes += 1
        
        # Update activity score
        self._update_activity_score(performance, event)
        
        # Update last activity time
        match_data['last_activity'] = event.timestamp
    
    def _check_phase_transition(self, match_id: str, event: MatchEvent):
        """Check if the match should transition to a new phase"""
        match_data = self.active_matches[match_id]
        current_phase = match_data['current_phase']
        
        # Determine new phase based on event
        new_phase = self._determine_phase_from_event(event, current_phase)
        
        if new_phase != current_phase:
            # Record phase transition
            phase_duration = event.timestamp - match_data['phase_start_time']
            
            # Store phase statistics
            if 'phase_stats' not in match_data:
                match_data['phase_stats'] = []
            
            phase_stat = PhaseStatistics(
                phase=current_phase,
                total_duration=phase_duration,
                fighter_dominance={},
                action_count=len([e for e in self.match_events[match_id] if e.phase == current_phase]),
                transition_count=1,
                intensity_level=self._calculate_phase_intensity(match_id, current_phase)
            )
            match_data['phase_stats'].append(phase_stat)
            
            # Update to new phase
            match_data['current_phase'] = new_phase
            match_data['phase_start_time'] = event.timestamp
            
            self.logger.debug(f"Phase transition in {match_id}: {current_phase.value} -> {new_phase.value}")
    
    def _determine_phase_from_event(self, event: MatchEvent, current_phase: MatchPhase) -> MatchPhase:
        """Determine match phase based on event"""
        if event.event_type == ActionType.TAKEDOWN:
            return MatchPhase.TOP_POSITION
        elif event.event_type == ActionType.SWEEP:
            return MatchPhase.TOP_POSITION
        elif event.event_type == ActionType.GUARD_PASS:
            return MatchPhase.TOP_POSITION
        elif event.event_type == ActionType.SUBMISSION_ATTEMPT:
            return MatchPhase.SUBMISSION_ATTEMPT
        elif event.technical_details.get('position') == 'guard':
            return MatchPhase.GUARD
        elif event.technical_details.get('position') == 'standing':
            return MatchPhase.STANDUP
        else:
            return current_phase  # No change
    
    def _update_match_flow(self, match_id: str, event: MatchEvent):
        """Update match flow analysis"""
        match_data = self.active_matches[match_id]
        match_flow = match_data['match_flow']
        
        # Check for momentum changes
        if event.event_type in [ActionType.POINTS, ActionType.SUBMISSION_ATTEMPT]:
            scores = self._get_current_scores(match_id)
            if len(scores) == 2:
                fighter_ids = list(scores.keys())
                score_diff = abs(scores[fighter_ids[0]] - scores[fighter_ids[1]])
                
                # Significant momentum shift
                if score_diff >= self.momentum_change_threshold:
                    leader = max(scores.items(), key=lambda x: x[1])[0]
                    match_flow.momentum_changes.append((event.timestamp, leader))
        
        # Track critical moments
        if (event.event_type == ActionType.SUBMISSION_ATTEMPT or 
            event.points_awarded >= 4 or
            event.technical_details.get('near_finish', False)):
            
            description = f"{event.event_type.value}"
            if event.points_awarded > 0:
                description += f" ({event.points_awarded} points)"
            
            match_flow.critical_moments.append((event.timestamp, event.fighter_id, description))
        
        # Update pace variations
        intensity = self._calculate_current_intensity(match_id)
        match_flow.pace_variations.append((event.timestamp, intensity))
    
    def _update_realtime_stats(self, match_id: str, event: MatchEvent):
        """Update real-time statistics"""
        match_data = self.active_matches[match_id]
        
        # Update technical scores
        for fighter_id in match_data['fighter_ids']:
            perf_key = f'performance_{fighter_id}'
            if perf_key in match_data:
                performance = match_data[perf_key]
                performance.technical_score = self._calculate_technical_score(match_id, fighter_id)
                performance.endurance_score = self._calculate_endurance_score(match_id, fighter_id)
    
    def _generate_match_analytics(self, match_id: str, total_duration: float, result_data: Dict[str, Any]) -> MatchAnalytics:
        """Generate comprehensive match analytics"""
        match_data = self.active_matches[match_id]
        
        # Get fighter performances
        fighter_performances = {}
        for fighter_id in match_data['fighter_ids']:
            perf_key = f'performance_{fighter_id}'
            if perf_key in match_data:
                fighter_performances[fighter_id] = match_data[perf_key]
        
        # Get phase statistics
        phase_statistics = match_data.get('phase_stats', [])
        
        # Get match flow
        match_flow = match_data['match_flow']
        
        # Calculate scores
        competitiveness_score = self._calculate_competitiveness(match_id)
        entertainment_value = self._calculate_entertainment_value(match_id)
        technical_level = self._calculate_technical_level(match_id)
        
        # Get final scores
        final_score = self._get_current_scores(match_id)
        
        # Generate insights
        key_insights = self._generate_key_insights(match_id, fighter_performances, result_data)
        
        return MatchAnalytics(
            match_id=match_id,
            fighter_performances=fighter_performances,
            phase_statistics=phase_statistics,
            match_flow=match_flow,
            total_duration=total_duration,
            winner=result_data.get('winner'),
            win_method=result_data.get('method'),
            competitiveness_score=competitiveness_score,
            entertainment_value=entertainment_value,
            technical_level=technical_level,
            final_score=final_score,
            key_insights=key_insights
        )
    
    def _calculate_current_momentum(self, match_id: str) -> Dict[str, float]:
        """Calculate current momentum for each fighter"""
        if match_id not in self.active_matches:
            return {}
        
        # Get recent events (last 60 seconds)
        current_time = time.time()
        recent_events = [
            e for e in self.match_events[match_id]
            if current_time - e.timestamp <= 60
        ]
        
        momentum = {}
        match_data = self.active_matches[match_id]
        
        for fighter_id in match_data['fighter_ids']:
            fighter_events = [e for e in recent_events if e.fighter_id == fighter_id]
            
            # Calculate momentum based on recent activity and success
            score = 0.0
            for event in fighter_events:
                if event.event_type == ActionType.POINTS:
                    score += event.points_awarded * 2
                elif event.event_type == ActionType.ADVANTAGE:
                    score += 1
                elif event.event_type == ActionType.SUBMISSION_ATTEMPT:
                    score += 1.5
                elif event.event_type in [ActionType.TAKEDOWN, ActionType.SWEEP, ActionType.GUARD_PASS]:
                    score += 1
            
            # Normalize to 0-1 scale
            momentum[fighter_id] = min(1.0, score / 10.0)
        
        return momentum
    
    def _get_current_scores(self, match_id: str) -> Dict[str, int]:
        """Get current point scores for fighters"""
        if match_id not in self.active_matches:
            return {}
        
        scores = {}
        match_data = self.active_matches[match_id]
        
        for fighter_id in match_data['fighter_ids']:
            perf_key = f'performance_{fighter_id}'
            if perf_key in match_data:
                scores[fighter_id] = match_data[perf_key].total_points
        
        return scores
    
    def _update_activity_score(self, performance: FighterMatchPerformance, event: MatchEvent):
        """Update fighter's activity score"""
        # Simple activity scoring based on event type
        activity_points = {
            ActionType.POINTS: 3,
            ActionType.SUBMISSION_ATTEMPT: 2,
            ActionType.TAKEDOWN: 2,
            ActionType.SWEEP: 2,
            ActionType.GUARD_PASS: 2,
            ActionType.ADVANTAGE: 1,
            ActionType.ESCAPE: 1
        }
        
        points = activity_points.get(event.event_type, 0)
        # Rolling average with decay
        performance.activity_score = performance.activity_score * 0.9 + points * 0.1
    
    def _calculate_phase_intensity(self, match_id: str, phase: MatchPhase) -> MatchIntensity:
        """Calculate intensity level for a phase"""
        phase_events = [e for e in self.match_events[match_id] if e.phase == phase]
        
        if not phase_events:
            return MatchIntensity.LOW
        
        # Count high-intensity events
        high_intensity_events = len([
            e for e in phase_events
            if e.event_type in [ActionType.SUBMISSION_ATTEMPT, ActionType.POINTS]
            or e.points_awarded >= 3
        ])
        
        event_rate = len(phase_events) / max(1, len(phase_events))  # Events per unit time
        
        if high_intensity_events >= 3 or event_rate > 0.5:
            return MatchIntensity.EXPLOSIVE
        elif high_intensity_events >= 2 or event_rate > 0.3:
            return MatchIntensity.HIGH
        elif high_intensity_events >= 1 or event_rate > 0.1:
            return MatchIntensity.MODERATE
        else:
            return MatchIntensity.LOW
    
    def _calculate_current_intensity(self, match_id: str) -> float:
        """Calculate current match intensity"""
        current_time = time.time()
        window_events = [
            e for e in self.match_events[match_id]
            if current_time - e.timestamp <= self.intensity_calculation_window
        ]
        
        if not window_events:
            return 0.0
        
        # Weight events by type
        intensity = 0.0
        for event in window_events:
            if event.event_type == ActionType.SUBMISSION_ATTEMPT:
                intensity += 3.0
            elif event.event_type == ActionType.POINTS:
                intensity += event.points_awarded
            elif event.event_type in [ActionType.TAKEDOWN, ActionType.SWEEP]:
                intensity += 1.5
            else:
                intensity += 1.0
        
        return min(10.0, intensity / len(window_events))
    
    def _calculate_technical_score(self, match_id: str, fighter_id: str) -> float:
        """Calculate technical proficiency score"""
        fighter_events = [e for e in self.match_events[match_id] if e.fighter_id == fighter_id]
        
        if not fighter_events:
            return 0.0
        
        technical_points = 0.0
        for event in fighter_events:
            if event.event_type == ActionType.SUBMISSION_ATTEMPT:
                technical_points += 2.0
            elif event.event_type in [ActionType.SWEEP, ActionType.GUARD_PASS]:
                technical_points += 1.5
            elif event.points_awarded >= 3:
                technical_points += 1.0
        
        return min(10.0, technical_points / max(1, len(fighter_events)) * 10)
    
    def _calculate_endurance_score(self, match_id: str, fighter_id: str) -> float:
        """Calculate endurance score based on performance over time"""
        fighter_events = [e for e in self.match_events[match_id] if e.fighter_id == fighter_id]
        
        if len(fighter_events) < 4:
            return 5.0  # Neutral score
        
        # Split events into early and late periods
        mid_point = len(fighter_events) // 2
        early_events = fighter_events[:mid_point]
        late_events = fighter_events[mid_point:]
        
        early_activity = len(early_events)
        late_activity = len(late_events)
        
        if early_activity == 0:
            return 10.0 if late_activity > 0 else 5.0
        
        # Higher score if activity maintained or increased
        ratio = late_activity / early_activity
        return min(10.0, 5.0 + ratio * 2.5)
    
    def _calculate_competitiveness(self, match_id: str) -> float:
        """Calculate how competitive/close the match was"""
        scores = self._get_current_scores(match_id)
        
        if len(scores) != 2:
            return 0.5
        
        score_values = list(scores.values())
        total_points = sum(score_values)
        
        if total_points == 0:
            return 1.0  # No score = very competitive
        
        score_diff = abs(score_values[0] - score_values[1])
        
        # Normalize - smaller difference = more competitive
        competitiveness = max(0.0, 1.0 - (score_diff / max(1, total_points)))
        
        return competitiveness
    
    def _calculate_entertainment_value(self, match_id: str) -> float:
        """Calculate entertainment value for spectators"""
        events = self.match_events[match_id]
        
        if not events:
            return 0.0
        
        # Count exciting events
        exciting_events = len([
            e for e in events
            if e.event_type == ActionType.SUBMISSION_ATTEMPT
            or e.points_awarded >= 3
            or e.event_type in [ActionType.TAKEDOWN, ActionType.SWEEP]
        ])
        
        # Factor in momentum changes
        match_data = self.active_matches.get(match_id, {})
        momentum_changes = len(match_data.get('match_flow', MatchFlow([], [], [], [])).momentum_changes)
        
        # Combine factors
        event_density = exciting_events / max(1, len(events))
        momentum_factor = min(1.0, momentum_changes / 5.0)
        
        return min(1.0, (event_density + momentum_factor) / 2)
    
    def _calculate_technical_level(self, match_id: str) -> float:
        """Calculate overall technical level of the match"""
        match_data = self.active_matches[match_id]
        
        # Average technical scores of both fighters
        technical_scores = []
        for fighter_id in match_data['fighter_ids']:
            tech_score = self._calculate_technical_score(match_id, fighter_id)
            technical_scores.append(tech_score)
        
        if not technical_scores:
            return 0.0
        
        return statistics.mean(technical_scores) / 10.0  # Normalize to 0-1
    
    def _generate_key_insights(self, match_id: str, performances: Dict[str, FighterMatchPerformance], result_data: Dict[str, Any]) -> List[str]:
        """Generate key insights about the match"""
        insights = []
        
        if len(performances) == 2:
            fighter_ids = list(performances.keys())
            perf1, perf2 = performances[fighter_ids[0]], performances[fighter_ids[1]]
            
            # Scoring insights
            if perf1.total_points + perf2.total_points == 0:
                insights.append("Low-scoring tactical match with no points awarded")
            elif max(perf1.total_points, perf2.total_points) >= 8:
                insights.append("High-scoring match with dominant performance")
            
            # Submission insights
            total_sub_attempts = perf1.submission_attempts + perf2.submission_attempts
            if total_sub_attempts >= 5:
                insights.append("Submission-heavy match with high finishing attempts")
            elif total_sub_attempts == 0:
                insights.append("Point-focused match with no submission attempts")
            
            # Activity insights
            if perf1.activity_score > 7 or perf2.activity_score > 7:
                insights.append("High-activity match with aggressive fighters")
            
            # Competitive insights
            score_diff = abs(perf1.total_points - perf2.total_points)
            if score_diff <= 2:
                insights.append("Very competitive match with close scoring")
            elif score_diff >= 8:
                insights.append("Dominant performance with significant score difference")
        
        # Match flow insights
        match_data = self.active_matches.get(match_id, {})
        match_flow = match_data.get('match_flow')
        if match_flow and len(match_flow.momentum_changes) >= 3:
            insights.append("Back-and-forth match with multiple momentum shifts")
        
        return insights[:5]  # Limit to top 5 insights
    
    def get_analytics_summary(self) -> Dict[str, Any]:
        """Get summary of analytics system"""
        with self.analytics_lock:
            return {
                'total_matches_analyzed': self.total_matches_analyzed,
                'active_matches': len(self.active_matches),
                'completed_matches': len(self.completed_matches),
                'cache_size': len(self.analysis_cache)
            }
    
    def compare_matches(self, match_ids: List[str]) -> Dict[str, Any]:
        """Compare analytics between multiple matches"""
        try:
            matches = []
            for match_id in match_ids:
                if match_id in self.completed_matches:
                    matches.append(self.completed_matches[match_id])
            
            if len(matches) < 2:
                return {'error': 'Need at least 2 completed matches for comparison'}
            
            # Compare key metrics
            comparison = {
                'total_matches': len(matches),
                'average_duration': statistics.mean([m.total_duration for m in matches]),
                'average_competitiveness': statistics.mean([m.competitiveness_score for m in matches]),
                'average_entertainment': statistics.mean([m.entertainment_value for m in matches]),
                'average_technical_level': statistics.mean([m.technical_level for m in matches]),
                'win_methods': defaultdict(int)
            }
            
            # Count win methods
            for match in matches:
                if match.win_method:
                    comparison['win_methods'][match.win_method] += 1
            
            return comparison
            
        except Exception as e:
            self.logger.error(f"Error comparing matches: {e}")
            return {'error': str(e)}

# Global match analyzer instance
match_analyzer = MatchAnalyzer()

def initialize_match_analytics() -> MatchAnalyzer:
    """Initialize the match analytics system"""
    global match_analyzer
    match_analyzer = MatchAnalyzer()
    return match_analyzer