"""
Production-grade match state machine for BJJ competition scoring.
Ensures scoring only occurs during valid match states and follows IBJJF rules.
"""

import time
from enum import Enum
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import threading
import json

class MatchState(Enum):
    """IBJJF match states"""
    NOT_STARTED = "not_started"
    COMBATE = "combate"  # Active fighting
    PAUSE = "pause"  # Temporary pause (injury, uniform fix, etc.)
    REFEREE_REVIEW = "referee_review"  # Reviewing a scoring decision
    ADVANTAGE_WINDOW = "advantage_window"  # 3-second window for advantages
    SUBMISSION_ATTEMPT = "submission_attempt"  # Active submission
    MATCH_ENDED = "match_ended"
    DISQUALIFIED = "disqualified"

class ScoringAction(Enum):
    """Valid scoring actions in BJJ"""
    SWEEP = "sweep"  # 2 points
    PASS = "pass"  # 3 points
    KNEE_ON_BELLY = "knee_on_belly"  # 2 points
    MOUNT = "mount"  # 4 points
    BACK_CONTROL = "back_control"  # 4 points
    TAKEDOWN = "takedown"  # 2 points
    ADVANTAGE = "advantage"  # 1 advantage
    PENALTY = "penalty"  # 1 penalty
    SUBMISSION = "submission"  # Instant win

class MatchStateMachine:
    """
    State machine that enforces IBJJF match rules and validates all scoring actions.
    """
    
    def __init__(self, match_duration_minutes: int = 5):
        """
        Initialize match state machine.
        
        Args:
            match_duration_minutes: Match duration (5 for white/blue, 6-10 for higher belts)
        """
        self.state = MatchState.NOT_STARTED
        self.match_duration = timedelta(minutes=match_duration_minutes)
        
        # Timing
        self.start_time: Optional[datetime] = None
        self.pause_start: Optional[datetime] = None
        self.total_pause_time = timedelta(0)
        self.match_end_time: Optional[datetime] = None
        
        # Position tracking for validation
        self.current_position = "neutral"
        self.position_start_time: Optional[datetime] = None
        self.last_scoring_position = None
        self.last_scoring_time: Optional[datetime] = None
        
        # Advantage window tracking
        self.advantage_window_start: Optional[datetime] = None
        self.advantage_window_action = None
        
        # Score tracking
        self.scores = {
            "fighter_1": {"points": 0, "advantages": 0, "penalties": 0},
            "fighter_2": {"points": 0, "advantages": 0, "penalties": 0}
        }
        
        # History for replay and validation
        self.action_history: List[Dict] = []
        self.state_history: List[Tuple[MatchState, datetime]] = []
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Validation rules
        self.position_hold_time = timedelta(seconds=3)  # 3 seconds for scoring
        self.sweep_recovery_time = timedelta(seconds=3)  # Can't score immediately after being swept
        self.same_position_cooldown = timedelta(seconds=20)  # Can't score same position twice quickly
        
    def start_match(self) -> bool:
        """Start the match."""
        with self.lock:
            if self.state != MatchState.NOT_STARTED:
                return False
            
            self.state = MatchState.COMBATE
            self.start_time = datetime.now()
            self._record_state_change(MatchState.COMBATE)
            return True
    
    def pause_match(self, reason: str = "") -> bool:
        """Pause the match."""
        with self.lock:
            if self.state != MatchState.COMBATE:
                return False
            
            self.state = MatchState.PAUSE
            self.pause_start = datetime.now()
            self._record_state_change(MatchState.PAUSE, {"reason": reason})
            return True
    
    def resume_match(self) -> bool:
        """Resume from pause."""
        with self.lock:
            if self.state != MatchState.PAUSE:
                return False
            
            if self.pause_start:
                self.total_pause_time += datetime.now() - self.pause_start
                self.pause_start = None
            
            self.state = MatchState.COMBATE
            self._record_state_change(MatchState.COMBATE)
            return True
    
    def end_match(self, reason: str = "time") -> bool:
        """End the match."""
        with self.lock:
            if self.state in [MatchState.MATCH_ENDED, MatchState.DISQUALIFIED]:
                return False
            
            self.state = MatchState.MATCH_ENDED
            self.match_end_time = datetime.now()
            self._record_state_change(MatchState.MATCH_ENDED, {"reason": reason})
            return True
    
    def validate_scoring_action(self, action: ScoringAction, fighter: str, 
                              confidence: float = 1.0) -> Dict:
        """
        Validate if a scoring action is allowed in current state.
        
        Args:
            action: The scoring action to validate
            fighter: Which fighter ('fighter_1' or 'fighter_2')
            confidence: Confidence level of the detection (0-1)
            
        Returns:
            Dict with validation result and reason
        """
        with self.lock:
            result = {
                "allowed": False,
                "reason": "",
                "action": action.value,
                "fighter": fighter,
                "state": self.state.value,
                "confidence": confidence
            }
            
            # Check match state
            if self.state == MatchState.NOT_STARTED:
                result["reason"] = "Match has not started"
                return result
            
            if self.state == MatchState.MATCH_ENDED:
                result["reason"] = "Match has ended"
                return result
            
            if self.state == MatchState.DISQUALIFIED:
                result["reason"] = "Match ended by disqualification"
                return result
            
            # Penalties can be given during pause
            if action == ScoringAction.PENALTY:
                result["allowed"] = True
                result["reason"] = "Penalty awarded"
                return result
            
            # Other actions require active combat
            if self.state != MatchState.COMBATE:
                result["reason"] = f"Cannot score during {self.state.value}"
                return result
            
            # Check time remaining
            if self._get_time_remaining() <= timedelta(0):
                result["reason"] = "Time has expired"
                self.end_match("time")
                return result
            
            # Validate specific scoring rules
            if action in [ScoringAction.SWEEP, ScoringAction.PASS, ScoringAction.MOUNT, 
                         ScoringAction.BACK_CONTROL, ScoringAction.KNEE_ON_BELLY]:
                
                # Check if position was held for 3 seconds
                if not self._validate_position_hold():
                    result["reason"] = "Position not held for 3 seconds"
                    return result
                
                # Check cooldown for same position
                if not self._validate_position_cooldown(action):
                    result["reason"] = "Same position scored too recently (20s cooldown)"
                    return result
                
                # Check sweep recovery time
                if action == ScoringAction.SWEEP and not self._validate_sweep_recovery():
                    result["reason"] = "Cannot score immediately after being swept"
                    return result
            
            # Submission ends match immediately
            if action == ScoringAction.SUBMISSION:
                result["allowed"] = True
                result["reason"] = "Submission - match ending"
                self.end_match("submission")
                return result
            
            # Action is allowed
            result["allowed"] = True
            result["reason"] = "Valid scoring action"
            return result
    
    def record_scoring(self, action: ScoringAction, fighter: str, points: int) -> bool:
        """
        Record a validated scoring action.
        
        Args:
            action: The scoring action
            fighter: Which fighter scored
            points: Points awarded
            
        Returns:
            True if recorded successfully
        """
        with self.lock:
            # Update scores
            if action == ScoringAction.ADVANTAGE:
                self.scores[fighter]["advantages"] += 1
            elif action == ScoringAction.PENALTY:
                opponent = "fighter_2" if fighter == "fighter_1" else "fighter_1"
                self.scores[opponent]["penalties"] += 1
            else:
                self.scores[fighter]["points"] += points
            
            # Record in history
            self.action_history.append({
                "timestamp": datetime.now().isoformat(),
                "action": action.value,
                "fighter": fighter,
                "points": points,
                "match_time": self._get_match_time().total_seconds(),
                "scores_after": self.scores.copy()
            })
            
            # Update position tracking
            self.last_scoring_position = action
            self.last_scoring_time = datetime.now()
            
            return True
    
    def update_position(self, position: str, confidence: float = 1.0):
        """
        Update current position for validation tracking.
        
        Args:
            position: Current position name
            confidence: Detection confidence
        """
        with self.lock:
            if position != self.current_position:
                self.current_position = position
                self.position_start_time = datetime.now()
    
    def get_match_status(self) -> Dict:
        """Get complete match status."""
        with self.lock:
            return {
                "state": self.state.value,
                "match_time": self._get_match_time().total_seconds() if self.start_time else 0,
                "time_remaining": self._get_time_remaining().total_seconds() if self.start_time else self.match_duration.total_seconds(),
                "scores": self.scores.copy(),
                "current_position": self.current_position,
                "can_score": self.state == MatchState.COMBATE,
                "match_duration": self.match_duration.total_seconds()
            }
    
    def get_action_history(self) -> List[Dict]:
        """Get scoring history for review."""
        with self.lock:
            return self.action_history.copy()
    
    def _get_match_time(self) -> timedelta:
        """Get elapsed match time (excluding pauses)."""
        if not self.start_time:
            return timedelta(0)
        
        if self.match_end_time:
            total = self.match_end_time - self.start_time
        else:
            total = datetime.now() - self.start_time
        
        # Subtract pause time
        if self.pause_start:
            total -= (datetime.now() - self.pause_start)
        
        return total - self.total_pause_time
    
    def _get_time_remaining(self) -> timedelta:
        """Get time remaining in match."""
        return self.match_duration - self._get_match_time()
    
    def _validate_position_hold(self) -> bool:
        """Check if position was held for required time."""
        if not self.position_start_time:
            return False
        
        hold_time = datetime.now() - self.position_start_time
        return hold_time >= self.position_hold_time
    
    def _validate_position_cooldown(self, action: ScoringAction) -> bool:
        """Check if enough time passed since scoring same position."""
        if not self.last_scoring_time or self.last_scoring_position != action:
            return True
        
        time_since = datetime.now() - self.last_scoring_time
        return time_since >= self.same_position_cooldown
    
    def _validate_sweep_recovery(self) -> bool:
        """Check sweep recovery time."""
        # Check if opponent was recently swept
        for action in reversed(self.action_history[-5:]):  # Check last 5 actions
            if action["action"] == "sweep":
                time_since = datetime.now() - datetime.fromisoformat(action["timestamp"])
                if time_since < self.sweep_recovery_time:
                    return False
        return True
    
    def _record_state_change(self, new_state: MatchState, metadata: Dict = None):
        """Record state change in history."""
        self.state_history.append((new_state, datetime.now()))
        if metadata:
            self.action_history.append({
                "timestamp": datetime.now().isoformat(),
                "type": "state_change",
                "state": new_state.value,
                "metadata": metadata
            })


class MatchValidator:
    """
    Validates referee gestures against match state machine.
    """
    
    def __init__(self, state_machine: MatchStateMachine):
        self.state_machine = state_machine
        self.gesture_to_action = {
            "2_fingers": ScoringAction.SWEEP,
            "3_fingers": ScoringAction.PASS,
            "4_fingers": ScoringAction.MOUNT,
            "advantage": ScoringAction.ADVANTAGE,
            "penalty": ScoringAction.PENALTY
        }
        
        self.action_points = {
            ScoringAction.SWEEP: 2,
            ScoringAction.PASS: 3,
            ScoringAction.MOUNT: 4,
            ScoringAction.BACK_CONTROL: 4,
            ScoringAction.KNEE_ON_BELLY: 2,
            ScoringAction.TAKEDOWN: 2,
            ScoringAction.ADVANTAGE: 0,
            ScoringAction.PENALTY: 0,
            ScoringAction.SUBMISSION: 0
        }
    
    def process_gesture(self, gesture: str, fighter: str, confidence: float = 1.0) -> Dict:
        """
        Process a referee gesture through validation.
        
        Args:
            gesture: Detected gesture name
            fighter: Which fighter to award to
            confidence: Detection confidence
            
        Returns:
            Validation result with scoring info
        """
        # Map gesture to action
        action = self.gesture_to_action.get(gesture)
        if not action:
            return {
                "valid": False,
                "reason": f"Unknown gesture: {gesture}",
                "scored": False
            }
        
        # Validate through state machine
        validation = self.state_machine.validate_scoring_action(action, fighter, confidence)
        
        if validation["allowed"]:
            # Record the scoring
            points = self.action_points[action]
            self.state_machine.record_scoring(action, fighter, points)
            
            return {
                "valid": True,
                "reason": validation["reason"],
                "scored": True,
                "action": action.value,
                "fighter": fighter,
                "points": points,
                "match_status": self.state_machine.get_match_status()
            }
        else:
            return {
                "valid": False,
                "reason": validation["reason"],
                "scored": False,
                "match_status": self.state_machine.get_match_status()
            }