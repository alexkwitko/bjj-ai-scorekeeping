#!/usr/bin/env python3
"""
Fighter Statistics System
Comprehensive statistics tracking and analysis for individual fighters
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

class StatCategory(Enum):
    SCORING = "scoring"
    SUBMISSIONS = "submissions"
    POSITIONS = "positions"
    TECHNIQUES = "techniques"
    PERFORMANCE = "performance"
    MATCH_OUTCOMES = "match_outcomes"

class MatchOutcome(Enum):
    WIN = "win"
    LOSS = "loss"
    DRAW = "draw"
    DQ = "disqualification"
    UNKNOWN = "unknown"

class WinMethod(Enum):
    POINTS = "points"
    SUBMISSION = "submission"
    ADVANTAGE = "advantage"
    PENALTY = "penalty"
    REFEREE_DECISION = "referee_decision"
    DISQUALIFICATION = "disqualification"

@dataclass
class ScoringStats:
    total_points_scored: int = 0
    total_advantages: int = 0
    total_penalties_received: int = 0
    points_breakdown: Dict[int, int] = field(default_factory=lambda: {2: 0, 3: 0, 4: 0})  # point_value -> count
    average_points_per_match: float = 0.0
    highest_scoring_match: int = 0
    comeback_victories: int = 0  # Won despite being behind
    shutout_victories: int = 0   # Won without opponent scoring

@dataclass
class SubmissionStats:
    total_submission_attempts: int = 0
    successful_submissions: int = 0
    submission_success_rate: float = 0.0
    times_submitted: int = 0
    submission_defense_rate: float = 0.0
    favorite_submission: Optional[str] = None
    submission_breakdown: Dict[str, int] = field(default_factory=dict)  # technique -> count
    fastest_submission: float = float('inf')
    average_submission_time: float = 0.0
    submission_positions: Dict[str, int] = field(default_factory=dict)  # position -> count

@dataclass
class PositionalStats:
    dominant_positions_achieved: Dict[str, int] = field(default_factory=dict)  # position -> count
    time_in_dominant_positions: Dict[str, float] = field(default_factory=dict)  # position -> seconds
    position_transitions: Dict[str, Dict[str, int]] = field(default_factory=dict)  # from_pos -> to_pos -> count
    guard_passes: int = 0
    guard_pass_success_rate: float = 0.0
    sweeps_executed: int = 0
    sweep_success_rate: float = 0.0
    takedowns: int = 0
    takedown_success_rate: float = 0.0

@dataclass
class TechniqueStats:
    technique_attempts: Dict[str, int] = field(default_factory=dict)
    technique_success_rate: Dict[str, float] = field(default_factory=dict)
    signature_techniques: List[Tuple[str, float]] = field(default_factory=list)  # (technique, success_rate)
    technique_combinations: Dict[str, int] = field(default_factory=dict)  # combo -> count
    counters_used: Dict[str, int] = field(default_factory=dict)  # counter -> count

@dataclass
class PerformanceStats:
    match_duration_average: float = 0.0
    stamina_score: float = 0.0  # Performance in later rounds
    pressure_score: float = 0.0  # Ability to maintain pressure
    scramble_success_rate: float = 0.0
    recovery_rate: float = 0.0  # Ability to recover from bad positions
    consistency_score: float = 0.0
    improvement_trend: float = 0.0  # Getting better over time

@dataclass
class MatchRecord:
    total_matches: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    disqualifications: int = 0
    win_rate: float = 0.0
    win_methods: Dict[WinMethod, int] = field(default_factory=dict)
    recent_form: List[MatchOutcome] = field(default_factory=list)  # Last 10 matches
    longest_win_streak: int = 0
    current_streak: int = 0
    streak_type: Optional[MatchOutcome] = None

@dataclass
class FighterProfile:
    fighter_id: str
    name: Optional[str] = None
    belt_level: Optional[str] = None
    weight_class: Optional[str] = None
    team: Optional[str] = None
    age_group: Optional[str] = None
    first_seen: float = 0.0
    last_active: float = 0.0
    total_competition_time: float = 0.0  # Total seconds competed

@dataclass
class ComprehensiveFighterStats:
    profile: FighterProfile
    scoring_stats: ScoringStats = field(default_factory=ScoringStats)
    submission_stats: SubmissionStats = field(default_factory=SubmissionStats)
    positional_stats: PositionalStats = field(default_factory=PositionalStats)
    technique_stats: TechniqueStats = field(default_factory=TechniqueStats)
    performance_stats: PerformanceStats = field(default_factory=PerformanceStats)
    match_record: MatchRecord = field(default_factory=MatchRecord)
    last_updated: float = 0.0

class FighterStatistics:
    """Comprehensive fighter statistics tracking system"""
    
    def __init__(self):
        # Fighter data storage
        self.fighter_stats = {}  # fighter_id -> ComprehensiveFighterStats
        self.match_history = defaultdict(list)  # fighter_id -> List[match_data]
        
        # Real-time tracking
        self.active_matches = {}  # match_id -> match_data
        self.session_stats = defaultdict(dict)  # fighter_id -> current session stats
        
        # Analysis parameters
        self.min_matches_for_trends = 5
        self.recent_matches_window = 10
        self.performance_weight_decay = 0.8  # How much recent performance matters
        
        # Statistics cache
        self.stats_cache = {}
        self.cache_expiry = {}
        self.cache_ttl = 180  # 3 minutes
        
        # Threading
        self.stats_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def create_fighter_profile(self, fighter_id: str, **profile_data) -> bool:
        """Create or update a fighter profile"""
        try:
            with self.stats_lock:
                if fighter_id not in self.fighter_stats:
                    # Create new profile
                    profile = FighterProfile(
                        fighter_id=fighter_id,
                        first_seen=time.time(),
                        last_active=time.time(),
                        **profile_data
                    )
                    
                    self.fighter_stats[fighter_id] = ComprehensiveFighterStats(
                        profile=profile,
                        last_updated=time.time()
                    )
                    
                    self.logger.info(f"Created fighter profile: {fighter_id}")
                else:
                    # Update existing profile
                    stats = self.fighter_stats[fighter_id]
                    for key, value in profile_data.items():
                        if hasattr(stats.profile, key):
                            setattr(stats.profile, key, value)
                    
                    stats.profile.last_active = time.time()
                    stats.last_updated = time.time()
                
                return True
                
        except Exception as e:
            self.logger.error(f"Error creating fighter profile: {e}")
            return False
    
    def record_scoring_event(self, fighter_id: str, points: int, event_type: str = "points", match_context: Dict[str, Any] = None) -> bool:
        """Record a scoring event for a fighter"""
        try:
            with self.stats_lock:
                if fighter_id not in self.fighter_stats:
                    self.create_fighter_profile(fighter_id)
                
                stats = self.fighter_stats[fighter_id]
                scoring = stats.scoring_stats
                
                if event_type == "points":
                    scoring.total_points_scored += points
                    if points in scoring.points_breakdown:
                        scoring.points_breakdown[points] += 1
                    
                    # Track highest scoring match
                    current_match_points = self.session_stats.get(fighter_id, {}).get('match_points', 0) + points
                    self.session_stats[fighter_id]['match_points'] = current_match_points
                    if current_match_points > scoring.highest_scoring_match:
                        scoring.highest_scoring_match = current_match_points
                
                elif event_type == "advantage":
                    scoring.total_advantages += 1
                
                elif event_type == "penalty":
                    scoring.total_penalties_received += 1
                
                # Update averages
                self._update_scoring_averages(fighter_id)
                
                # Clear related cache
                self._invalidate_cache(fighter_id, "scoring")
                
                return True
                
        except Exception as e:
            self.logger.error(f"Error recording scoring event: {e}")
            return False
    
    def record_submission_event(self, fighter_id: str, event_data: Dict[str, Any]) -> bool:
        """Record a submission-related event"""
        try:
            with self.stats_lock:
                if fighter_id not in self.fighter_stats:
                    self.create_fighter_profile(fighter_id)
                
                stats = self.fighter_stats[fighter_id]
                submission = stats.submission_stats
                
                event_type = event_data.get('event_type')  # attempt, success, defense, submitted
                technique = event_data.get('technique')
                position = event_data.get('position')
                duration = event_data.get('duration', 0.0)
                
                if event_type == "attempt":
                    submission.total_submission_attempts += 1
                    if technique:
                        submission.submission_breakdown[technique] = submission.submission_breakdown.get(technique, 0) + 1
                
                elif event_type == "success":
                    submission.successful_submissions += 1
                    if duration > 0:
                        if duration < submission.fastest_submission:
                            submission.fastest_submission = duration
                        
                        # Update average submission time
                        times = [duration]  # Would need to track all times in practice
                        submission.average_submission_time = statistics.mean(times)
                
                elif event_type == "submitted":
                    submission.times_submitted += 1
                
                # Update rates
                if submission.total_submission_attempts > 0:
                    submission.submission_success_rate = (submission.successful_submissions / submission.total_submission_attempts) * 100
                
                if submission.times_submitted > 0 and submission.total_submission_attempts > 0:
                    submission.submission_defense_rate = ((submission.total_submission_attempts - submission.times_submitted) / submission.total_submission_attempts) * 100
                
                # Update favorite submission
                if submission.submission_breakdown:
                    submission.favorite_submission = max(submission.submission_breakdown, key=submission.submission_breakdown.get)
                
                # Track position
                if position and event_type in ["attempt", "success"]:
                    submission.submission_positions[position] = submission.submission_positions.get(position, 0) + 1
                
                self._invalidate_cache(fighter_id, "submissions")
                return True
                
        except Exception as e:
            self.logger.error(f"Error recording submission event: {e}")
            return False
    
    def record_positional_event(self, fighter_id: str, event_data: Dict[str, Any]) -> bool:
        """Record positional play events"""
        try:
            with self.stats_lock:
                if fighter_id not in self.fighter_stats:
                    self.create_fighter_profile(fighter_id)
                
                stats = self.fighter_stats[fighter_id]
                positional = stats.positional_stats
                
                event_type = event_data.get('event_type')  # position_achieved, transition, pass, sweep, takedown
                position = event_data.get('position')
                from_position = event_data.get('from_position')
                duration = event_data.get('duration', 0.0)
                success = event_data.get('success', False)
                
                if event_type == "position_achieved" and position:
                    positional.dominant_positions_achieved[position] = positional.dominant_positions_achieved.get(position, 0) + 1
                    if duration > 0:
                        positional.time_in_dominant_positions[position] = positional.time_in_dominant_positions.get(position, 0) + duration
                
                elif event_type == "transition" and from_position and position:
                    if from_position not in positional.position_transitions:
                        positional.position_transitions[from_position] = {}
                    positional.position_transitions[from_position][position] = positional.position_transitions[from_position].get(position, 0) + 1
                
                elif event_type == "guard_pass":
                    if success:
                        positional.guard_passes += 1
                    # Would need to track attempts for success rate
                
                elif event_type == "sweep":
                    if success:
                        positional.sweeps_executed += 1
                    # Would need to track attempts for success rate
                
                elif event_type == "takedown":
                    if success:
                        positional.takedowns += 1
                    # Would need to track attempts for success rate
                
                self._invalidate_cache(fighter_id, "positions")
                return True
                
        except Exception as e:
            self.logger.error(f"Error recording positional event: {e}")
            return False
    
    def record_match_result(self, fighter_id: str, result_data: Dict[str, Any]) -> bool:
        """Record a complete match result"""
        try:
            with self.stats_lock:
                if fighter_id not in self.fighter_stats:
                    self.create_fighter_profile(fighter_id)
                
                stats = self.fighter_stats[fighter_id]
                record = stats.match_record
                
                outcome = MatchOutcome(result_data.get('outcome', 'unknown'))
                win_method = WinMethod(result_data.get('win_method', 'points')) if outcome == MatchOutcome.WIN else None
                match_duration = result_data.get('duration', 0.0)
                opponent_id = result_data.get('opponent_id')
                
                # Update match counts
                record.total_matches += 1
                
                if outcome == MatchOutcome.WIN:
                    record.wins += 1
                elif outcome == MatchOutcome.LOSS:
                    record.losses += 1
                elif outcome == MatchOutcome.DRAW:
                    record.draws += 1
                elif outcome == MatchOutcome.DQ:
                    record.disqualifications += 1
                
                # Update win rate
                record.win_rate = (record.wins / record.total_matches) * 100
                
                # Track win methods
                if win_method:
                    record.win_methods[win_method] = record.win_methods.get(win_method, 0) + 1
                
                # Update recent form
                record.recent_form.append(outcome)
                if len(record.recent_form) > self.recent_matches_window:
                    record.recent_form.pop(0)
                
                # Update streaks
                if outcome in [MatchOutcome.WIN, MatchOutcome.LOSS]:
                    if record.streak_type == outcome or record.streak_type is None:
                        record.current_streak += 1
                        record.streak_type = outcome
                    else:
                        record.current_streak = 1
                        record.streak_type = outcome
                    
                    if outcome == MatchOutcome.WIN and record.current_streak > record.longest_win_streak:
                        record.longest_win_streak = record.current_streak
                
                # Update performance stats
                if match_duration > 0:
                    self._update_performance_stats(fighter_id, match_duration, result_data)
                
                # Store complete match data
                match_data = {
                    'timestamp': time.time(),
                    'opponent_id': opponent_id,
                    'outcome': outcome.value,
                    'win_method': win_method.value if win_method else None,
                    'duration': match_duration,
                    'points_scored': self.session_stats.get(fighter_id, {}).get('match_points', 0),
                    **result_data
                }
                self.match_history[fighter_id].append(match_data)
                
                # Reset session stats
                self.session_stats[fighter_id] = {}
                
                self._invalidate_cache(fighter_id, "all")
                return True
                
        except Exception as e:
            self.logger.error(f"Error recording match result: {e}")
            return False
    
    def get_fighter_statistics(self, fighter_id: str, categories: List[StatCategory] = None) -> Dict[str, Any]:
        """Get comprehensive statistics for a fighter"""
        try:
            if fighter_id not in self.fighter_stats:
                return {'error': 'Fighter not found'}
            
            categories = categories or list(StatCategory)
            cache_key = f"stats_{fighter_id}_{hash(tuple(sorted(cat.value for cat in categories)))}"
            
            if self._is_cache_valid(cache_key):
                return self.stats_cache[cache_key]
            
            with self.stats_lock:
                stats = self.fighter_stats[fighter_id]
                result = {
                    'fighter_id': fighter_id,
                    'profile': {
                        'name': stats.profile.name,
                        'belt_level': stats.profile.belt_level,
                        'weight_class': stats.profile.weight_class,
                        'team': stats.profile.team,
                        'age_group': stats.profile.age_group,
                        'first_seen': stats.profile.first_seen,
                        'last_active': stats.profile.last_active,
                        'total_competition_time': stats.profile.total_competition_time
                    }
                }
                
                if StatCategory.SCORING in categories:
                    result['scoring_stats'] = self._serialize_scoring_stats(stats.scoring_stats)
                
                if StatCategory.SUBMISSIONS in categories:
                    result['submission_stats'] = self._serialize_submission_stats(stats.submission_stats)
                
                if StatCategory.POSITIONS in categories:
                    result['positional_stats'] = self._serialize_positional_stats(stats.positional_stats)
                
                if StatCategory.TECHNIQUES in categories:
                    result['technique_stats'] = self._serialize_technique_stats(stats.technique_stats)
                
                if StatCategory.PERFORMANCE in categories:
                    result['performance_stats'] = self._serialize_performance_stats(stats.performance_stats)
                
                if StatCategory.MATCH_OUTCOMES in categories:
                    result['match_record'] = self._serialize_match_record(stats.match_record)
                
                # Add derived insights
                result['insights'] = self._generate_fighter_insights(fighter_id)
                
                self._cache_result(cache_key, result)
                return result
                
        except Exception as e:
            self.logger.error(f"Error getting fighter statistics: {e}")
            return {'error': str(e)}
    
    def compare_fighters(self, fighter_ids: List[str], categories: List[StatCategory] = None) -> Dict[str, Any]:
        """Compare statistics between multiple fighters"""
        try:
            if len(fighter_ids) < 2:
                return {'error': 'At least 2 fighters required for comparison'}
            
            categories = categories or [StatCategory.SCORING, StatCategory.MATCH_OUTCOMES, StatCategory.SUBMISSIONS]
            
            comparison_data = {}
            for fighter_id in fighter_ids:
                fighter_stats = self.get_fighter_statistics(fighter_id, categories)
                if 'error' not in fighter_stats:
                    comparison_data[fighter_id] = fighter_stats
            
            if len(comparison_data) < 2:
                return {'error': 'Not enough valid fighters for comparison'}
            
            # Generate comparative insights
            insights = self._generate_comparison_insights(comparison_data, categories)
            
            return {
                'fighters': comparison_data,
                'comparison_insights': insights,
                'categories_compared': [cat.value for cat in categories]
            }
            
        except Exception as e:
            self.logger.error(f"Error comparing fighters: {e}")
            return {'error': str(e)}
    
    def get_fighter_rankings(self, category: StatCategory, limit: int = 10) -> List[Dict[str, Any]]:
        """Get fighter rankings for a specific category"""
        try:
            with self.stats_lock:
                rankings = []
                
                for fighter_id, stats in self.fighter_stats.items():
                    score = self._calculate_category_score(stats, category)
                    if score is not None:
                        rankings.append({
                            'fighter_id': fighter_id,
                            'name': stats.profile.name or fighter_id,
                            'belt_level': stats.profile.belt_level,
                            'score': score,
                            'matches_played': stats.match_record.total_matches
                        })
                
                # Sort by score (descending)
                rankings.sort(key=lambda x: x['score'], reverse=True)
                
                return rankings[:limit]
                
        except Exception as e:
            self.logger.error(f"Error generating rankings: {e}")
            return []
    
    def _update_scoring_averages(self, fighter_id: str):
        """Update scoring averages for a fighter"""
        stats = self.fighter_stats[fighter_id]
        if stats.match_record.total_matches > 0:
            stats.scoring_stats.average_points_per_match = stats.scoring_stats.total_points_scored / stats.match_record.total_matches
    
    def _update_performance_stats(self, fighter_id: str, match_duration: float, match_data: Dict[str, Any]):
        """Update performance statistics"""
        stats = self.fighter_stats[fighter_id]
        performance = stats.performance_stats
        
        # Update average match duration
        if performance.match_duration_average == 0:
            performance.match_duration_average = match_duration
        else:
            # Weighted average
            weight = 0.8
            performance.match_duration_average = performance.match_duration_average * weight + match_duration * (1 - weight)
        
        # Update total competition time
        stats.profile.total_competition_time += match_duration
        
        # Calculate other performance metrics (simplified)
        performance.consistency_score = self._calculate_consistency_score(fighter_id)
        performance.improvement_trend = self._calculate_improvement_trend(fighter_id)
    
    def _calculate_consistency_score(self, fighter_id: str) -> float:
        """Calculate consistency score based on recent performance variance"""
        try:
            matches = self.match_history[fighter_id][-10:]  # Last 10 matches
            if len(matches) < 3:
                return 0.5
            
            # Calculate score variance
            scores = []
            for match in matches:
                score = match.get('points_scored', 0)
                if match.get('outcome') == 'win':
                    score += 10  # Bonus for winning
                scores.append(score)
            
            if not scores:
                return 0.5
            
            mean_score = statistics.mean(scores)
            variance = statistics.variance(scores) if len(scores) > 1 else 0
            
            # Lower variance = higher consistency
            consistency = max(0, 1 - (variance / (mean_score + 1)) * 0.1)
            return min(1.0, consistency)
            
        except Exception:
            return 0.5
    
    def _calculate_improvement_trend(self, fighter_id: str) -> float:
        """Calculate improvement trend over time"""
        try:
            matches = self.match_history[fighter_id]
            if len(matches) < 5:
                return 0.0
            
            # Split into early and recent matches
            split_point = len(matches) // 2
            early_matches = matches[:split_point]
            recent_matches = matches[split_point:]
            
            # Calculate win rates
            early_wins = sum(1 for m in early_matches if m.get('outcome') == 'win')
            recent_wins = sum(1 for m in recent_matches if m.get('outcome') == 'win')
            
            early_rate = early_wins / len(early_matches)
            recent_rate = recent_wins / len(recent_matches)
            
            return recent_rate - early_rate
            
        except Exception:
            return 0.0
    
    def _calculate_category_score(self, stats: ComprehensiveFighterStats, category: StatCategory) -> Optional[float]:
        """Calculate a single score for ranking purposes"""
        try:
            if category == StatCategory.SCORING:
                return stats.scoring_stats.average_points_per_match
            elif category == StatCategory.MATCH_OUTCOMES:
                return stats.match_record.win_rate
            elif category == StatCategory.SUBMISSIONS:
                return stats.submission_stats.submission_success_rate
            elif category == StatCategory.PERFORMANCE:
                return stats.performance_stats.consistency_score
            else:
                return None
        except Exception:
            return None
    
    def _serialize_scoring_stats(self, scoring: ScoringStats) -> Dict[str, Any]:
        """Convert scoring stats to JSON-serializable format"""
        return {
            'total_points_scored': scoring.total_points_scored,
            'total_advantages': scoring.total_advantages,
            'total_penalties_received': scoring.total_penalties_received,
            'points_breakdown': scoring.points_breakdown,
            'average_points_per_match': scoring.average_points_per_match,
            'highest_scoring_match': scoring.highest_scoring_match,
            'comeback_victories': scoring.comeback_victories,
            'shutout_victories': scoring.shutout_victories
        }
    
    def _serialize_submission_stats(self, submission: SubmissionStats) -> Dict[str, Any]:
        """Convert submission stats to JSON-serializable format"""
        return {
            'total_submission_attempts': submission.total_submission_attempts,
            'successful_submissions': submission.successful_submissions,
            'submission_success_rate': submission.submission_success_rate,
            'times_submitted': submission.times_submitted,
            'submission_defense_rate': submission.submission_defense_rate,
            'favorite_submission': submission.favorite_submission,
            'submission_breakdown': submission.submission_breakdown,
            'fastest_submission': submission.fastest_submission if submission.fastest_submission != float('inf') else None,
            'average_submission_time': submission.average_submission_time,
            'submission_positions': submission.submission_positions
        }
    
    def _serialize_positional_stats(self, positional: PositionalStats) -> Dict[str, Any]:
        """Convert positional stats to JSON-serializable format"""
        return {
            'dominant_positions_achieved': positional.dominant_positions_achieved,
            'time_in_dominant_positions': positional.time_in_dominant_positions,
            'position_transitions': positional.position_transitions,
            'guard_passes': positional.guard_passes,
            'guard_pass_success_rate': positional.guard_pass_success_rate,
            'sweeps_executed': positional.sweeps_executed,
            'sweep_success_rate': positional.sweep_success_rate,
            'takedowns': positional.takedowns,
            'takedown_success_rate': positional.takedown_success_rate
        }
    
    def _serialize_technique_stats(self, technique: TechniqueStats) -> Dict[str, Any]:
        """Convert technique stats to JSON-serializable format"""
        return {
            'technique_attempts': technique.technique_attempts,
            'technique_success_rate': technique.technique_success_rate,
            'signature_techniques': technique.signature_techniques,
            'technique_combinations': technique.technique_combinations,
            'counters_used': technique.counters_used
        }
    
    def _serialize_performance_stats(self, performance: PerformanceStats) -> Dict[str, Any]:
        """Convert performance stats to JSON-serializable format"""
        return {
            'match_duration_average': performance.match_duration_average,
            'stamina_score': performance.stamina_score,
            'pressure_score': performance.pressure_score,
            'scramble_success_rate': performance.scramble_success_rate,
            'recovery_rate': performance.recovery_rate,
            'consistency_score': performance.consistency_score,
            'improvement_trend': performance.improvement_trend
        }
    
    def _serialize_match_record(self, record: MatchRecord) -> Dict[str, Any]:
        """Convert match record to JSON-serializable format"""
        return {
            'total_matches': record.total_matches,
            'wins': record.wins,
            'losses': record.losses,
            'draws': record.draws,
            'disqualifications': record.disqualifications,
            'win_rate': record.win_rate,
            'win_methods': {method.value: count for method, count in record.win_methods.items()},
            'recent_form': [outcome.value for outcome in record.recent_form],
            'longest_win_streak': record.longest_win_streak,
            'current_streak': record.current_streak,
            'streak_type': record.streak_type.value if record.streak_type else None
        }
    
    def _generate_fighter_insights(self, fighter_id: str) -> List[str]:
        """Generate insights about a fighter's performance"""
        insights = []
        stats = self.fighter_stats[fighter_id]
        
        # Win rate insights
        if stats.match_record.win_rate > 80:
            insights.append("Exceptional win rate - dominant competitor")
        elif stats.match_record.win_rate > 60:
            insights.append("Strong win rate - consistent performer")
        elif stats.match_record.win_rate < 30:
            insights.append("Low win rate - room for significant improvement")
        
        # Submission insights
        if stats.submission_stats.submission_success_rate > 70:
            insights.append("Highly effective submission game")
        if stats.submission_stats.submission_defense_rate > 80:
            insights.append("Excellent submission defense")
        
        # Scoring insights
        if stats.scoring_stats.average_points_per_match > 8:
            insights.append("High-scoring fighter - aggressive point accumulation")
        
        # Performance insights
        if stats.performance_stats.improvement_trend > 0.2:
            insights.append("Showing strong improvement trend")
        elif stats.performance_stats.improvement_trend < -0.2:
            insights.append("Performance may be declining - needs attention")
        
        if stats.performance_stats.consistency_score > 0.8:
            insights.append("Very consistent performance across matches")
        
        return insights
    
    def _generate_comparison_insights(self, comparison_data: Dict[str, Dict], categories: List[StatCategory]) -> List[str]:
        """Generate insights from fighter comparisons"""
        insights = []
        
        if StatCategory.MATCH_OUTCOMES in categories:
            # Find highest win rate
            best_wr = max(comparison_data.items(), key=lambda x: x[1].get('match_record', {}).get('win_rate', 0))
            insights.append(f"Highest win rate: {best_wr[1]['profile'].get('name', best_wr[0])} ({best_wr[1].get('match_record', {}).get('win_rate', 0):.1f}%)")
        
        if StatCategory.SUBMISSIONS in categories:
            # Find best submission rate
            best_sub = max(comparison_data.items(), key=lambda x: x[1].get('submission_stats', {}).get('submission_success_rate', 0))
            insights.append(f"Best submission success rate: {best_sub[1]['profile'].get('name', best_sub[0])} ({best_sub[1].get('submission_stats', {}).get('submission_success_rate', 0):.1f}%)")
        
        return insights
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cached result is still valid"""
        return (cache_key in self.stats_cache and 
                cache_key in self.cache_expiry and
                time.time() < self.cache_expiry[cache_key])
    
    def _cache_result(self, cache_key: str, result: Any):
        """Cache calculation result"""
        self.stats_cache[cache_key] = result
        self.cache_expiry[cache_key] = time.time() + self.cache_ttl
    
    def _invalidate_cache(self, fighter_id: str, category: str):
        """Invalidate cache entries for a fighter/category"""
        keys_to_remove = []
        for key in self.stats_cache.keys():
            if fighter_id in key and (category == "all" or category in key):
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            if key in self.stats_cache:
                del self.stats_cache[key]
            if key in self.cache_expiry:
                del self.cache_expiry[key]
    
    def get_system_statistics(self) -> Dict[str, Any]:
        """Get overall system statistics"""
        with self.stats_lock:
            total_fighters = len(self.fighter_stats)
            total_matches = sum(stats.match_record.total_matches for stats in self.fighter_stats.values())
            
            return {
                'total_fighters_tracked': total_fighters,
                'total_matches_recorded': total_matches,
                'cache_size': len(self.stats_cache),
                'average_matches_per_fighter': total_matches / total_fighters if total_fighters > 0 else 0,
                'active_fighters': len([s for s in self.fighter_stats.values() 
                                      if time.time() - s.profile.last_active < 86400]),  # Active in last 24h
            }

# Global statistics system instance
fighter_statistics = FighterStatistics()

def initialize_fighter_statistics() -> FighterStatistics:
    """Initialize the fighter statistics system"""
    global fighter_statistics
    fighter_statistics = FighterStatistics()
    return fighter_statistics