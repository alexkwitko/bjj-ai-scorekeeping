"""
IBJJF Scoring System - Proper Implementation
Only valid gestures: 2, 3, 4 points and advantage
"""

import time
from enum import Enum
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging

class IJBJFPoints(Enum):
    """IBJJF point values"""
    ADVANTAGE = 0
    TWO_POINTS = 2
    THREE_POINTS = 3
    FOUR_POINTS = 4

class MatchState(Enum):
    """Match states"""
    NOT_STARTED = "not_started"
    FIGHTING = "fighting"
    PAUSED = "paused"
    ENDED = "ended"

@dataclass
class ScoringEvent:
    """Represents a scoring event"""
    timestamp: float
    fighter: str  # 'fighter1' or 'fighter2'
    points: int
    gesture_type: str
    confidence: float
    match_state: MatchState

class IJBJFScoringSystem:
    """
    Proper IBJJF scoring implementation
    Points only count during active fighting time
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Match state
        self.match_state = MatchState.NOT_STARTED
        self.match_start_time = None
        self.pause_start_time = None
        self.total_pause_time = 0
        
        # Scores
        self.fighter1_score = 0
        self.fighter2_score = 0
        self.fighter1_advantages = 0
        self.fighter2_advantages = 0
        self.fighter1_penalties = 0
        self.fighter2_penalties = 0
        
        # Scoring history
        self.scoring_events = []
        
        # Gesture validation
        self.last_gesture_time = 0
        self.gesture_cooldown = 1.0  # 1 second between scoring
        
    def start_match(self) -> bool:
        """Start the match"""
        if self.match_state != MatchState.NOT_STARTED:
            return False
        
        self.match_state = MatchState.FIGHTING
        self.match_start_time = time.time()
        self.logger.info("Match started")
        return True
    
    def pause_match(self) -> bool:
        """Pause the match"""
        if self.match_state != MatchState.FIGHTING:
            return False
        
        self.match_state = MatchState.PAUSED
        self.pause_start_time = time.time()
        self.logger.info("Match paused")
        return True
    
    def resume_match(self) -> bool:
        """Resume the match"""
        if self.match_state != MatchState.PAUSED:
            return False
        
        if self.pause_start_time:
            self.total_pause_time += time.time() - self.pause_start_time
            self.pause_start_time = None
        
        self.match_state = MatchState.FIGHTING
        self.logger.info("Match resumed")
        return True
    
    def end_match(self) -> Dict:
        """End the match and return final scores"""
        self.match_state = MatchState.ENDED
        
        active_time = self._get_active_match_time()
        
        return {
            'fighter1_score': self.fighter1_score,
            'fighter2_score': self.fighter2_score,
            'fighter1_advantages': self.fighter1_advantages,
            'fighter2_advantages': self.fighter2_advantages,
            'fighter1_penalties': self.fighter1_penalties,
            'fighter2_penalties': self.fighter2_penalties,
            'winner': self._determine_winner(),
            'active_time': active_time,
            'total_events': len(self.scoring_events)
        }
    
    def process_gesture(self, gesture_type: str, confidence: float, 
                       referee_arm: str = None) -> Optional[ScoringEvent]:
        """
        Process a detected gesture and award points if valid
        
        Args:
            gesture_type: Type of gesture detected (2_points, 3_points, 4_points, advantage)
            confidence: Detection confidence (0-1)
            referee_arm: Which arm made the gesture ('left' or 'right')
        
        Returns:
            ScoringEvent if points were awarded, None otherwise
        """
        
        # Only process during active fighting
        if self.match_state != MatchState.FIGHTING:
            self.logger.debug(f"Gesture ignored - match state: {self.match_state}")
            return None
        
        # Check confidence threshold
        if confidence < 0.7:
            self.logger.debug(f"Gesture ignored - low confidence: {confidence}")
            return None
        
        # Check cooldown
        current_time = time.time()
        if current_time - self.last_gesture_time < self.gesture_cooldown:
            self.logger.debug("Gesture ignored - cooldown period")
            return None
        
        # Validate gesture type
        if gesture_type not in ['2_points', '3_points', '4_points', 'advantage']:
            self.logger.debug(f"Invalid gesture type: {gesture_type}")
            return None
        
        # Determine which fighter scores (based on referee arm or other logic)
        fighter = self._determine_scoring_fighter(referee_arm)
        
        # Award points
        points = self._award_points(gesture_type, fighter)
        
        if points is not None:
            # Create scoring event
            event = ScoringEvent(
                timestamp=current_time,
                fighter=fighter,
                points=points,
                gesture_type=gesture_type,
                confidence=confidence,
                match_state=self.match_state
            )
            
            self.scoring_events.append(event)
            self.last_gesture_time = current_time
            
            self.logger.info(f"Points awarded: {fighter} +{points} ({gesture_type})")
            return event
        
        return None
    
    def _award_points(self, gesture_type: str, fighter: str) -> Optional[int]:
        """Award points based on gesture type"""
        
        if gesture_type == 'advantage':
            if fighter == 'fighter1':
                self.fighter1_advantages += 1
            else:
                self.fighter2_advantages += 1
            return 0  # Advantage is not points
        
        elif gesture_type == '2_points':
            points = 2
        elif gesture_type == '3_points':
            points = 3
        elif gesture_type == '4_points':
            points = 4
        else:
            return None
        
        # Add points to appropriate fighter
        if fighter == 'fighter1':
            self.fighter1_score += points
        else:
            self.fighter2_score += points
        
        return points
    
    def _determine_scoring_fighter(self, referee_arm: str) -> str:
        """
        Determine which fighter scores based on referee arm
        IBJJF standard: Referee points to the scoring fighter
        """
        
        # If no arm specified, default to fighter1
        if not referee_arm:
            return 'fighter1'
        
        # In IBJJF, referee typically points to scoring fighter
        # Left arm = fighter on referee's left (fighter1)
        # Right arm = fighter on referee's right (fighter2)
        if referee_arm == 'left':
            return 'fighter1'
        else:
            return 'fighter2'
    
    def _determine_winner(self) -> str:
        """
        Determine match winner based on IBJJF priority order:
        1. Points (highest priority)
        2. Advantages (tie-breaker #1) 
        3. Penalties (tie-breaker #2)
        4. Referee decision (last resort)
        """
        
        # 1️⃣ Points (Highest Priority)
        # Whoever has the most points wins
        if self.fighter1_score > self.fighter2_score:
            return 'fighter1'
        elif self.fighter2_score > self.fighter1_score:
            return 'fighter2'
        
        # Points are tied, move to advantages
        
        # 2️⃣ Advantages (Tie-Breaker #1)
        # If points are tied, competitor with more advantages wins
        if self.fighter1_advantages > self.fighter2_advantages:
            return 'fighter1'
        elif self.fighter2_advantages > self.fighter1_advantages:
            return 'fighter2'
        
        # Points and advantages are tied, move to penalties
        
        # 3️⃣ Penalties (Tie-Breaker #2) 
        # If points and advantages tied, competitor with FEWER penalties wins
        if self.fighter1_penalties < self.fighter2_penalties:
            return 'fighter1'
        elif self.fighter2_penalties < self.fighter1_penalties:
            return 'fighter2'
        
        # 4️⃣ Referee Decision (Last Resort)
        # If points, advantages, and penalties all tied
        # In real matches: 3 referees vote based on aggression, submission attempts, etc.
        return 'referee_decision'
    
    def _get_active_match_time(self) -> float:
        """Get total active fighting time (excluding pauses)"""
        if not self.match_start_time:
            return 0
        
        total_time = time.time() - self.match_start_time
        
        # Subtract pause time
        if self.pause_start_time:
            # Currently paused
            total_time -= (time.time() - self.pause_start_time)
        
        total_time -= self.total_pause_time
        
        return max(0, total_time)
    
    def get_current_scores(self) -> Dict:
        """Get current match scores"""
        return {
            'fighter1_score': self.fighter1_score,
            'fighter2_score': self.fighter2_score,
            'fighter1_advantages': self.fighter1_advantages,
            'fighter2_advantages': self.fighter2_advantages,
            'fighter1_penalties': self.fighter1_penalties,
            'fighter2_penalties': self.fighter2_penalties,
            'match_state': self.match_state.value,
            'active_time': self._get_active_match_time(),
            'current_leader': self._determine_winner() if self.match_state != MatchState.NOT_STARTED else None
        }
    
    def add_penalty(self, fighter: str) -> Dict:
        """
        Add penalty to fighter following IBJJF progression:
        1st: Verbal warning (no score change)
        2nd: Opponent gets 1 advantage  
        3rd: Opponent gets 2 points
        4th: Disqualification
        
        Args:
            fighter: 'fighter1' or 'fighter2'
            
        Returns:
            Dict with penalty details and actions taken
        """
        
        if self.match_state != MatchState.FIGHTING:
            return {'success': False, 'error': 'Match not active'}
        
        # Increment penalty count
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
            'action_taken': None,
            'match_ended': False
        }
        
        # Apply IBJJF penalty progression
        if current_penalties == 1:
            # 1st: Verbal warning only
            result['action_taken'] = 'verbal_warning'
            result['description'] = '1st penalty: Verbal warning'
            self.logger.info(f"1st penalty to {fighter}: Verbal warning")
            
        elif current_penalties == 2:
            # 2nd: Opponent gets 1 advantage
            if opponent == 'fighter1':
                self.fighter1_advantages += 1
            else:
                self.fighter2_advantages += 1
            
            result['action_taken'] = 'advantage_to_opponent'
            result['description'] = f'2nd penalty: {opponent} awarded 1 advantage'
            self.logger.info(f"2nd penalty to {fighter}: {opponent} gets advantage")
            
        elif current_penalties == 3:
            # 3rd: Opponent gets 2 points
            if opponent == 'fighter1':
                self.fighter1_score += 2
            else:
                self.fighter2_score += 2
            
            result['action_taken'] = 'points_to_opponent'
            result['description'] = f'3rd penalty: {opponent} awarded 2 points'
            self.logger.info(f"3rd penalty to {fighter}: {opponent} gets 2 points")
            
        elif current_penalties >= 4:
            # 4th: Disqualification
            self.match_state = MatchState.ENDED
            result['action_taken'] = 'disqualification'
            result['description'] = f'4th penalty: {fighter} disqualified'
            result['match_ended'] = True
            result['winner'] = opponent
            self.logger.info(f"4th penalty to {fighter}: DISQUALIFIED. {opponent} wins")
        
        return result
    
    def reset_scores(self):
        """Reset all scores for new match"""
        self.match_state = MatchState.NOT_STARTED
        self.match_start_time = None
        self.pause_start_time = None
        self.total_pause_time = 0
        
        self.fighter1_score = 0
        self.fighter2_score = 0
        self.fighter1_advantages = 0
        self.fighter2_advantages = 0
        self.fighter1_penalties = 0
        self.fighter2_penalties = 0
        
        self.scoring_events = []
        self.last_gesture_time = 0
        
        self.logger.info("Scores reset for new match")

# Global instance
scoring_system = IJBJFScoringSystem()