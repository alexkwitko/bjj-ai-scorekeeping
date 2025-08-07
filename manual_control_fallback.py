"""
Manual Control Fallback System for BJJ AI Scorekeeping
Provides manual referee controls when ML gesture recognition fails
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import json

from control_gesture_classifier import ControlGesture

class ManualControlAction(Enum):
    """Manual control actions available to referees"""
    START_MATCH = "start_match"
    PAUSE_MATCH = "pause_match"
    RESUME_MATCH = "resume_match"
    END_MATCH = "end_match"
    
    AWARD_ADVANTAGE_F1 = "advantage_fighter_1"
    AWARD_ADVANTAGE_F2 = "advantage_fighter_2"
    AWARD_POINTS_F1 = "points_fighter_1"
    AWARD_POINTS_F2 = "points_fighter_2"
    
    ISSUE_PENALTY_F1 = "penalty_fighter_1"
    ISSUE_PENALTY_F2 = "penalty_fighter_2"
    
    DECLARE_WINNER_F1 = "winner_fighter_1"
    DECLARE_WINNER_F2 = "winner_fighter_2"
    DECLARE_DRAW = "declare_draw"
    
    RESET_MATCH = "reset_match"
    UNDO_LAST_ACTION = "undo_last"

@dataclass
class ManualControlEvent:
    """Manual control event record"""
    timestamp: datetime
    action: ManualControlAction
    referee_id: Optional[str]
    details: Dict[str, Any]
    match_time_seconds: float
    confirmation_required: bool = False
    confirmed: bool = False

class ManualControlFallback:
    """
    Manual control system that provides fallback when ML fails
    Integrates with existing match systems
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Control history for undo functionality
        self.control_history: List[ManualControlEvent] = []
        self.max_history = 50
        
        # System state
        self.ml_failure_count = 0
        self.manual_mode_active = False
        self.last_ml_success_time = datetime.now()
        
        # Fallback thresholds
        self.ml_failure_threshold = 5  # Switch to manual after 5 failures
        self.ml_timeout_minutes = 2    # Switch to manual after 2 minutes of no ML
        
        # Actions that require confirmation
        self.confirmation_required_actions = {
            ManualControlAction.END_MATCH,
            ManualControlAction.DECLARE_WINNER_F1,
            ManualControlAction.DECLARE_WINNER_F2,
            ManualControlAction.RESET_MATCH,
        }
    
    def record_ml_failure(self, error: str, gesture_type: Optional[str] = None):
        """Record ML gesture recognition failure"""
        self.ml_failure_count += 1
        self.logger.warning(f"ML failure #{self.ml_failure_count}: {error}")
        
        # Switch to manual mode if too many failures
        if self.ml_failure_count >= self.ml_failure_threshold:
            self.activate_manual_mode(f"ML failure threshold reached ({self.ml_failure_count})")
    
    def record_ml_success(self):
        """Record successful ML gesture recognition"""
        self.ml_failure_count = max(0, self.ml_failure_count - 1)  # Slowly decrease failure count
        self.last_ml_success_time = datetime.now()
        
        # Deactivate manual mode if ML is working well
        if self.manual_mode_active and self.ml_failure_count == 0:
            self.deactivate_manual_mode("ML system recovered")
    
    def check_ml_timeout(self):
        """Check if ML system has timed out"""
        time_since_success = (datetime.now() - self.last_ml_success_time).total_seconds() / 60
        
        if time_since_success > self.ml_timeout_minutes and not self.manual_mode_active:
            self.activate_manual_mode(f"ML timeout ({time_since_success:.1f} minutes)")
    
    def activate_manual_mode(self, reason: str):
        """Activate manual control mode"""
        if not self.manual_mode_active:
            self.manual_mode_active = True
            self.logger.warning(f"🔧 Manual control mode ACTIVATED: {reason}")
            return True
        return False
    
    def deactivate_manual_mode(self, reason: str):
        """Deactivate manual control mode"""
        if self.manual_mode_active:
            self.manual_mode_active = False
            self.logger.info(f"✅ Manual control mode DEACTIVATED: {reason}")
            return True
        return False
    
    def execute_manual_action(self, 
                            action: ManualControlAction,
                            referee_id: Optional[str] = None,
                            details: Optional[Dict] = None,
                            match_time_seconds: float = 0.0) -> Dict[str, Any]:
        """
        Execute manual control action
        """
        try:
            # Create event record
            event = ManualControlEvent(
                timestamp=datetime.now(),
                action=action,
                referee_id=referee_id,
                details=details or {},
                match_time_seconds=match_time_seconds,
                confirmation_required=action in self.confirmation_required_actions
            )
            
            # Check if confirmation is required
            if event.confirmation_required:
                return self._request_confirmation(event)
            
            # Execute the action
            result = self._execute_action(event)
            
            # Record in history
            if result['success']:
                self.control_history.append(event)
                if len(self.control_history) > self.max_history:
                    self.control_history.pop(0)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Manual action execution failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'action': action.value
            }
    
    def confirm_action(self, event_id: str, confirmed: bool) -> Dict[str, Any]:
        """
        Confirm a pending action that required confirmation
        """
        # In a real implementation, this would look up pending confirmations
        # For now, just simulate confirmation
        if confirmed:
            return {
                'success': True,
                'message': 'Action confirmed and executed',
                'action': 'confirmed'
            }
        else:
            return {
                'success': False,
                'message': 'Action cancelled by referee',
                'action': 'cancelled'
            }
    
    def _request_confirmation(self, event: ManualControlEvent) -> Dict[str, Any]:
        """
        Request confirmation for critical actions
        """
        return {
            'success': False,
            'confirmation_required': True,
            'event_id': str(id(event)),  # Simple ID generation
            'action': event.action.value,
            'message': f'Confirm action: {event.action.value}',
            'details': event.details
        }
    
    def _execute_action(self, event: ManualControlEvent) -> Dict[str, Any]:
        """
        Execute the actual control action
        """
        action = event.action
        details = event.details
        
        # Match control actions
        if action == ManualControlAction.START_MATCH:
            return self._start_match()
        elif action == ManualControlAction.PAUSE_MATCH:
            return self._pause_match(details.get('reason', 'Manual pause'))
        elif action == ManualControlAction.RESUME_MATCH:
            return self._resume_match()
        elif action == ManualControlAction.END_MATCH:
            return self._end_match(details.get('reason', 'Manual end'))
        
        # Scoring actions
        elif action == ManualControlAction.AWARD_ADVANTAGE_F1:
            return self._award_advantage(1)
        elif action == ManualControlAction.AWARD_ADVANTAGE_F2:
            return self._award_advantage(2)
        elif action == ManualControlAction.AWARD_POINTS_F1:
            return self._award_points(1, details.get('points', 2))
        elif action == ManualControlAction.AWARD_POINTS_F2:
            return self._award_points(2, details.get('points', 2))
        
        # Penalty actions
        elif action == ManualControlAction.ISSUE_PENALTY_F1:
            return self._issue_penalty(1, details.get('penalty_type', 'stalling'))
        elif action == ManualControlAction.ISSUE_PENALTY_F2:
            return self._issue_penalty(2, details.get('penalty_type', 'stalling'))
        
        # Winner declaration
        elif action == ManualControlAction.DECLARE_WINNER_F1:
            return self._declare_winner(1, details.get('method', 'manual'))
        elif action == ManualControlAction.DECLARE_WINNER_F2:
            return self._declare_winner(2, details.get('method', 'manual'))
        elif action == ManualControlAction.DECLARE_DRAW:
            return self._declare_draw()
        
        # System actions
        elif action == ManualControlAction.RESET_MATCH:
            return self._reset_match()
        elif action == ManualControlAction.UNDO_LAST_ACTION:
            return self._undo_last_action()
        
        else:
            return {
                'success': False,
                'error': f'Unknown action: {action.value}',
                'action': action.value
            }
    
    def _start_match(self) -> Dict[str, Any]:
        """Start match manually"""
        try:
            # This would integrate with the match state system
            return {
                'success': True,
                'message': 'Match started manually',
                'action': 'start_match'
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _pause_match(self, reason: str) -> Dict[str, Any]:
        """Pause match manually"""
        try:
            return {
                'success': True,
                'message': f'Match paused manually: {reason}',
                'action': 'pause_match'
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _resume_match(self) -> Dict[str, Any]:
        """Resume match manually"""
        try:
            return {
                'success': True,
                'message': 'Match resumed manually',
                'action': 'resume_match'
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _end_match(self, reason: str) -> Dict[str, Any]:
        """End match manually"""
        try:
            return {
                'success': True,
                'message': f'Match ended manually: {reason}',
                'action': 'end_match'
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _award_advantage(self, fighter_number: int) -> Dict[str, Any]:
        """Award advantage manually"""
        try:
            return {
                'success': True,
                'message': f'Advantage awarded to Fighter {fighter_number}',
                'action': f'advantage_fighter_{fighter_number}',
                'fighter': fighter_number,
                'points': 0,
                'advantages': 1
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _award_points(self, fighter_number: int, points: int) -> Dict[str, Any]:
        """Award points manually"""
        try:
            return {
                'success': True,
                'message': f'{points} points awarded to Fighter {fighter_number}',
                'action': f'points_fighter_{fighter_number}',
                'fighter': fighter_number,
                'points': points,
                'advantages': 0
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _issue_penalty(self, fighter_number: int, penalty_type: str) -> Dict[str, Any]:
        """Issue penalty manually"""
        try:
            return {
                'success': True,
                'message': f'Penalty ({penalty_type}) issued to Fighter {fighter_number}',
                'action': f'penalty_fighter_{fighter_number}',
                'fighter': fighter_number,
                'penalty_type': penalty_type
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _declare_winner(self, fighter_number: int, method: str) -> Dict[str, Any]:
        """Declare winner manually"""
        try:
            return {
                'success': True,
                'message': f'Fighter {fighter_number} declared winner ({method})',
                'action': f'winner_fighter_{fighter_number}',
                'winner': fighter_number,
                'method': method
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _declare_draw(self) -> Dict[str, Any]:
        """Declare draw manually"""
        try:
            return {
                'success': True,
                'message': 'Match declared a draw',
                'action': 'draw',
                'winner': None
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _reset_match(self) -> Dict[str, Any]:
        """Reset match manually"""
        try:
            # Clear history when match is reset
            self.control_history.clear()
            return {
                'success': True,
                'message': 'Match reset manually',
                'action': 'reset_match'
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _undo_last_action(self) -> Dict[str, Any]:
        """Undo last action"""
        try:
            if not self.control_history:
                return {
                    'success': False,
                    'error': 'No actions to undo'
                }
            
            last_action = self.control_history.pop()
            return {
                'success': True,
                'message': f'Undid action: {last_action.action.value}',
                'action': 'undo',
                'undone_action': last_action.action.value
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def get_manual_control_status(self) -> Dict[str, Any]:
        """Get current manual control system status"""
        time_since_ml_success = (datetime.now() - self.last_ml_success_time).total_seconds()
        
        return {
            'manual_mode_active': self.manual_mode_active,
            'ml_failure_count': self.ml_failure_count,
            'ml_failure_threshold': self.ml_failure_threshold,
            'time_since_ml_success_seconds': time_since_ml_success,
            'ml_timeout_minutes': self.ml_timeout_minutes,
            'control_history_count': len(self.control_history),
            'available_actions': [action.value for action in ManualControlAction]
        }
    
    def get_available_manual_actions(self) -> Dict[str, List[str]]:
        """Get categorized list of available manual actions"""
        return {
            'match_control': [
                ManualControlAction.START_MATCH.value,
                ManualControlAction.PAUSE_MATCH.value,
                ManualControlAction.RESUME_MATCH.value,
                ManualControlAction.END_MATCH.value,
            ],
            'scoring': [
                ManualControlAction.AWARD_ADVANTAGE_F1.value,
                ManualControlAction.AWARD_ADVANTAGE_F2.value,
                ManualControlAction.AWARD_POINTS_F1.value,
                ManualControlAction.AWARD_POINTS_F2.value,
            ],
            'penalties': [
                ManualControlAction.ISSUE_PENALTY_F1.value,
                ManualControlAction.ISSUE_PENALTY_F2.value,
            ],
            'match_end': [
                ManualControlAction.DECLARE_WINNER_F1.value,
                ManualControlAction.DECLARE_WINNER_F2.value,
                ManualControlAction.DECLARE_DRAW.value,
            ],
            'system': [
                ManualControlAction.RESET_MATCH.value,
                ManualControlAction.UNDO_LAST_ACTION.value,
            ]
        }

# Global manual control fallback instance
manual_fallback_system = None

def initialize_manual_fallback():
    """Initialize the manual control fallback system"""
    global manual_fallback_system
    manual_fallback_system = ManualControlFallback()
    return manual_fallback_system

def get_manual_fallback():
    """Get the global manual fallback system"""
    global manual_fallback_system
    if manual_fallback_system is None:
        manual_fallback_system = initialize_manual_fallback()
    return manual_fallback_system