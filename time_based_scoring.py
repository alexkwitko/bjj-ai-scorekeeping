"""
Time-Based Scoring System
Points only count during active fighting time
"""

import time
from enum import Enum
from typing import Dict, Optional
from dataclasses import dataclass
import logging

class MatchTimer:
    """
    Accurate match timing system
    Tracks active fighting time vs paused time
    """
    
    def __init__(self, match_duration: int = 300):  # 5 minutes default
        self.match_duration = match_duration  # Total match time in seconds
        self.start_time = None
        self.pause_time = None
        self.total_pause_duration = 0
        self.is_running = False
        self.is_paused = False
        
        self.logger = logging.getLogger(__name__)
    
    def start_match(self) -> bool:
        """Start the match timer"""
        if self.is_running:
            return False
        
        self.start_time = time.time()
        self.is_running = True
        self.is_paused = False
        self.total_pause_duration = 0
        
        self.logger.info("Match timer started")
        return True
    
    def pause_match(self) -> bool:
        """Pause the match timer"""
        if not self.is_running or self.is_paused:
            return False
        
        self.pause_time = time.time()
        self.is_paused = True
        
        self.logger.info("Match timer paused")
        return True
    
    def resume_match(self) -> bool:
        """Resume the match timer"""
        if not self.is_running or not self.is_paused:
            return False
        
        pause_duration = time.time() - self.pause_time
        self.total_pause_duration += pause_duration
        self.pause_time = None
        self.is_paused = False
        
        self.logger.info(f"Match timer resumed (paused for {pause_duration:.1f}s)")
        return True
    
    def stop_match(self) -> Dict:
        """Stop the match timer"""
        if not self.is_running:
            return {'success': False, 'error': 'Match not running'}
        
        # If currently paused, add final pause duration
        if self.is_paused:
            pause_duration = time.time() - self.pause_time
            self.total_pause_duration += pause_duration
        
        total_elapsed = time.time() - self.start_time
        active_time = total_elapsed - self.total_pause_duration
        
        self.is_running = False
        self.is_paused = False
        
        result = {
            'success': True,
            'total_elapsed': total_elapsed,
            'active_fighting_time': active_time,
            'pause_time': self.total_pause_duration,
            'match_completed': active_time >= self.match_duration
        }
        
        self.logger.info(f"Match stopped - Active time: {active_time:.1f}s")
        return result
    
    def get_time_remaining(self) -> float:
        """Get remaining active fighting time"""
        if not self.is_running:
            return self.match_duration
        
        if self.is_paused:
            # Use time when pause started
            elapsed_active = (self.pause_time - self.start_time) - self.total_pause_duration
        else:
            # Current active time
            elapsed_active = (time.time() - self.start_time) - self.total_pause_duration
        
        remaining = max(0, self.match_duration - elapsed_active)
        return remaining
    
    def get_active_time_elapsed(self) -> float:
        """Get total active fighting time elapsed"""
        if not self.is_running:
            return 0
        
        if self.is_paused:
            return (self.pause_time - self.start_time) - self.total_pause_duration
        else:
            return (time.time() - self.start_time) - self.total_pause_duration
    
    def is_time_expired(self) -> bool:
        """Check if match time has expired"""
        return self.get_time_remaining() <= 0
    
    def can_score_points(self) -> bool:
        """Check if points can be scored (match active and time remaining)"""
        return self.is_running and not self.is_paused and not self.is_time_expired()

class TimeBasedScoringSystem:
    """
    Scoring system that only allows points during active fighting time
    """
    
    def __init__(self, match_duration: int = 300):
        self.timer = MatchTimer(match_duration)
        
        # Scores
        self.fighter1_score = 0
        self.fighter2_score = 0
        self.fighter1_advantages = 0
        self.fighter2_advantages = 0
        self.fighter1_penalties = 0
        self.fighter2_penalties = 0
        
        # Scoring events with timestamps
        self.scoring_events = []
        
        self.logger = logging.getLogger(__name__)
    
    def start_match(self) -> bool:
        """Start the match and timer"""
        success = self.timer.start_match()
        if success:
            self.logger.info("Time-based scoring match started")
        return success
    
    def pause_match(self) -> bool:
        """Pause the match - no scoring during pause"""
        success = self.timer.pause_match()
        if success:
            self.logger.info("Match paused - scoring disabled")
        return success
    
    def resume_match(self) -> bool:
        """Resume the match - scoring re-enabled"""
        success = self.timer.resume_match()
        if success:
            self.logger.info("Match resumed - scoring enabled")
        return success
    
    def end_match(self) -> Dict:
        """End the match and get final results"""
        timer_result = self.timer.stop_match()
        
        if not timer_result['success']:
            return timer_result
        
        final_results = {
            'match_results': {
                'fighter1_score': self.fighter1_score,
                'fighter2_score': self.fighter2_score,
                'fighter1_advantages': self.fighter1_advantages,
                'fighter2_advantages': self.fighter2_advantages,
                'fighter1_penalties': self.fighter1_penalties,
                'fighter2_penalties': self.fighter2_penalties,
                'winner': self._determine_winner(),
                'victory_type': self._get_victory_type()
            },
            'timing': timer_result,
            'scoring_events': self.scoring_events,
            'events_during_active_time': len([e for e in self.scoring_events if e['valid']])
        }
        
        self.logger.info(f"Match ended - Winner: {final_results['match_results']['winner']}")
        return final_results
    
    def award_points(self, fighter: str, points: int, gesture_type: str, confidence: float = 1.0) -> Dict:
        """
        Award points only during active fighting time
        
        Args:
            fighter: 'fighter1' or 'fighter2'
            points: 2, 3, or 4 points
            gesture_type: Type of scoring gesture
            confidence: Detection confidence
        
        Returns:
            Result of scoring attempt
        """
        
        current_time = time.time()
        active_time = self.timer.get_active_time_elapsed()
        can_score = self.timer.can_score_points()
        
        result = {
            'success': False,
            'fighter': fighter,
            'points': points,
            'gesture_type': gesture_type,
            'timestamp': current_time,
            'active_time': active_time,
            'time_remaining': self.timer.get_time_remaining(),
            'can_score': can_score,
            'reason': None
        }
        
        # Check if scoring is allowed
        if not can_score:
            if not self.timer.is_running:
                result['reason'] = 'Match not started'
            elif self.timer.is_paused:
                result['reason'] = 'Match is paused'
            elif self.timer.is_time_expired():
                result['reason'] = 'Time expired'
            else:
                result['reason'] = 'Unknown scoring restriction'
            
            result['valid'] = False
            self.scoring_events.append(result)
            
            self.logger.warning(f"Points denied for {fighter}: {result['reason']}")
            return result
        
        # Valid scoring - award points
        if fighter == 'fighter1':
            self.fighter1_score += points
        else:
            self.fighter2_score += points
        
        result['success'] = True
        result['valid'] = True
        result['new_score'] = self.fighter1_score if fighter == 'fighter1' else self.fighter2_score
        
        self.scoring_events.append(result)
        
        self.logger.info(f"Points awarded: {fighter} +{points} ({gesture_type}) - Active time: {active_time:.1f}s")
        return result
    
    def award_advantage(self, fighter: str, reason: str = "advantage") -> Dict:
        """Award advantage only during active fighting time"""
        
        current_time = time.time()
        active_time = self.timer.get_active_time_elapsed()
        can_score = self.timer.can_score_points()
        
        result = {
            'success': False,
            'fighter': fighter,
            'advantage': True,
            'reason': reason,
            'timestamp': current_time,
            'active_time': active_time,
            'can_score': can_score
        }
        
        if not can_score:
            result['valid'] = False
            self.scoring_events.append(result)
            return result
        
        # Award advantage
        if fighter == 'fighter1':
            self.fighter1_advantages += 1
        else:
            self.fighter2_advantages += 1
        
        result['success'] = True
        result['valid'] = True
        result['new_advantages'] = self.fighter1_advantages if fighter == 'fighter1' else self.fighter2_advantages
        
        self.scoring_events.append(result)
        
        self.logger.info(f"Advantage awarded: {fighter} ({reason}) - Active time: {active_time:.1f}s")
        return result
    
    def add_penalty(self, fighter: str) -> Dict:
        """Add penalty (penalties can occur during pauses)"""
        
        current_time = time.time()
        active_time = self.timer.get_active_time_elapsed()
        
        # Increment penalty
        if fighter == 'fighter1':
            self.fighter1_penalties += 1
            current_penalties = self.fighter1_penalties
            opponent = 'fighter2'
        else:
            self.fighter2_penalties += 1
            current_penalties = self.fighter2_penalties
            opponent = 'fighter1'
        
        result = {
            'success': True,
            'fighter': fighter,
            'penalty_number': current_penalties,
            'timestamp': current_time,
            'active_time': active_time,
            'valid': True,  # Penalties always valid
            'action_taken': None
        }
        
        # Apply IBJJF penalty progression
        if current_penalties == 1:
            result['action_taken'] = 'verbal_warning'
            result['description'] = '1st penalty: Verbal warning'
            
        elif current_penalties == 2:
            # Give advantage to opponent
            if opponent == 'fighter1':
                self.fighter1_advantages += 1
            else:
                self.fighter2_advantages += 1
            
            result['action_taken'] = 'advantage_to_opponent'
            result['description'] = f'2nd penalty: {opponent} gets advantage'
            
        elif current_penalties == 3:
            # Give 2 points to opponent
            if opponent == 'fighter1':
                self.fighter1_score += 2
            else:
                self.fighter2_score += 2
            
            result['action_taken'] = 'points_to_opponent'
            result['description'] = f'3rd penalty: {opponent} gets 2 points'
            
        elif current_penalties >= 4:
            # Disqualification - end match
            self.timer.stop_match()
            result['action_taken'] = 'disqualification'
            result['description'] = f'4th penalty: {fighter} disqualified'
            result['match_ended'] = True
        
        self.scoring_events.append(result)
        
        self.logger.info(f"Penalty #{current_penalties} to {fighter}: {result['description']}")
        return result
    
    def get_current_status(self) -> Dict:
        """Get current match status"""
        
        return {
            'timer': {
                'is_running': self.timer.is_running,
                'is_paused': self.timer.is_paused,
                'time_remaining': self.timer.get_time_remaining(),
                'active_time_elapsed': self.timer.get_active_time_elapsed(),
                'can_score': self.timer.can_score_points()
            },
            'scores': {
                'fighter1_score': self.fighter1_score,
                'fighter2_score': self.fighter2_score,
                'fighter1_advantages': self.fighter1_advantages,
                'fighter2_advantages': self.fighter2_advantages,
                'fighter1_penalties': self.fighter1_penalties,
                'fighter2_penalties': self.fighter2_penalties
            },
            'match_state': {
                'current_leader': self._determine_winner(),
                'total_events': len(self.scoring_events),
                'valid_events': len([e for e in self.scoring_events if e.get('valid', False)])
            }
        }
    
    def _determine_winner(self) -> str:
        """Determine winner using IBJJF rules"""
        
        # Points first
        if self.fighter1_score > self.fighter2_score:
            return 'fighter1'
        elif self.fighter2_score > self.fighter1_score:
            return 'fighter2'
        
        # Advantages second
        if self.fighter1_advantages > self.fighter2_advantages:
            return 'fighter1'
        elif self.fighter2_advantages > self.fighter1_advantages:
            return 'fighter2'
        
        # Penalties third (fewer wins)
        if self.fighter1_penalties < self.fighter2_penalties:
            return 'fighter1'
        elif self.fighter2_penalties < self.fighter1_penalties:
            return 'fighter2'
        
        return 'tied'
    
    def _get_victory_type(self) -> str:
        """Determine how the match was won"""
        
        # Check for disqualification
        if self.fighter1_penalties >= 4:
            return 'disqualification_fighter1'
        elif self.fighter2_penalties >= 4:
            return 'disqualification_fighter2'
        
        # Check for submission (would need separate tracking)
        
        # Check for time expiration
        if self.timer.is_time_expired():
            return 'decision'
        
        return 'time_limit'

# Global time-based scoring system
time_scoring = TimeBasedScoringSystem()