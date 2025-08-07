"""
IBJJF Penalty Escalation System for BJJ AI Scorekeeping
Implements official IBJJF penalty progression: Warnings → Penalties → Disqualification
"""

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging

class PenaltyType(Enum):
    """Types of penalties in IBJJF competitions"""
    # Minor infractions (warnings first)
    STALLING = "stalling"
    LACK_OF_COMBATIVITY = "lack_of_combativity" 
    AVOIDING_ENGAGEMENT = "avoiding_engagement"
    DEFENSIVE_GUARD_PULLING = "defensive_guard_pulling"
    
    # Major infractions (direct penalties)
    ILLEGAL_GRIP = "illegal_grip"
    CROSSING_BOUNDARIES = "crossing_boundaries"
    FORBIDDEN_TECHNIQUE = "forbidden_technique"
    UNSPORTSMANLIKE_CONDUCT = "unsportsmanlike_conduct"
    
    # Severe infractions (potential disqualification)
    SERIOUS_FOUL = "serious_foul"
    DANGEROUS_TECHNIQUE = "dangerous_technique"
    AGGRESSION_OUTSIDE_RULES = "aggression_outside_rules"
    REPEATED_VIOLATIONS = "repeated_violations"

class PenaltySeverity(Enum):
    """Severity levels for penalty escalation"""
    WARNING = "warning"
    PENALTY = "penalty" 
    DISQUALIFICATION = "disqualification"

@dataclass
class PenaltyEvent:
    """Data structure for penalty events"""
    penalty_type: PenaltyType
    severity: PenaltySeverity
    fighter_number: int
    match_time_seconds: int
    timestamp: datetime
    referee_id: Optional[str]
    description: str
    automatic: bool = False  # True if detected automatically, False if manual
    confidence: float = 1.0  # For automatic detections
    details: Dict[str, Any] = None

@dataclass
class FighterPenaltyRecord:
    """Track penalty history for a fighter"""
    fighter_number: int
    warnings: List[PenaltyEvent]
    penalties: List[PenaltyEvent]
    disqualifications: List[PenaltyEvent]
    total_warnings: int = 0
    total_penalties: int = 0
    disqualified: bool = False
    last_penalty_time: Optional[datetime] = None

class PenaltyEscalationSystem:
    """
    Manages penalty escalation according to IBJJF rules
    """
    
    def __init__(self, match_state_machine, database_manager=None, websocket_manager=None):
        self.match_state = match_state_machine
        self.db_manager = database_manager
        self.websocket_manager = websocket_manager
        self.logger = logging.getLogger(__name__)
        
        # Initialize fighter penalty records
        self.fighter_records = {
            1: FighterPenaltyRecord(fighter_number=1, warnings=[], penalties=[], disqualifications=[]),
            2: FighterPenaltyRecord(fighter_number=2, warnings=[], penalties=[], disqualifications=[])
        }
        
        # IBJJF penalty progression rules
        self.penalty_rules = {
            # Minor infractions: Warning → Warning → Penalty → Penalty → Disqualification
            PenaltyType.STALLING: {'warnings_before_penalty': 2, 'penalties_before_dq': 2},
            PenaltyType.LACK_OF_COMBATIVITY: {'warnings_before_penalty': 2, 'penalties_before_dq': 2},
            PenaltyType.AVOIDING_ENGAGEMENT: {'warnings_before_penalty': 2, 'penalties_before_dq': 2},
            PenaltyType.DEFENSIVE_GUARD_PULLING: {'warnings_before_penalty': 1, 'penalties_before_dq': 3},
            
            # Major infractions: Direct penalty → Penalty → Disqualification
            PenaltyType.ILLEGAL_GRIP: {'warnings_before_penalty': 0, 'penalties_before_dq': 2},
            PenaltyType.CROSSING_BOUNDARIES: {'warnings_before_penalty': 0, 'penalties_before_dq': 3},
            PenaltyType.FORBIDDEN_TECHNIQUE: {'warnings_before_penalty': 0, 'penalties_before_dq': 1},
            PenaltyType.UNSPORTSMANLIKE_CONDUCT: {'warnings_before_penalty': 0, 'penalties_before_dq': 1},
            
            # Severe infractions: Immediate disqualification
            PenaltyType.SERIOUS_FOUL: {'warnings_before_penalty': 0, 'penalties_before_dq': 0},
            PenaltyType.DANGEROUS_TECHNIQUE: {'warnings_before_penalty': 0, 'penalties_before_dq': 0},
            PenaltyType.AGGRESSION_OUTSIDE_RULES: {'warnings_before_penalty': 0, 'penalties_before_dq': 0},
            PenaltyType.REPEATED_VIOLATIONS: {'warnings_before_penalty': 0, 'penalties_before_dq': 0}
        }
        
        # Time-based penalty tracking
        self.stalling_detection_active = False
        self.stalling_start_times = {1: None, 2: None}
        self.stalling_threshold_seconds = 20  # 20 seconds of inactivity
        
        # Boundary crossing detection
        self.boundary_warnings = {1: 0, 2: 0}
        
        # Activity tracking for combativity
        self.last_activity_time = {1: datetime.now(), 2: datetime.now()}
        self.combativity_threshold_seconds = 30
        
    def assess_penalty(self, 
                      penalty_type: PenaltyType, 
                      fighter_number: int, 
                      match_time_seconds: int,
                      description: str = "",
                      referee_id: Optional[str] = None,
                      automatic: bool = False,
                      confidence: float = 1.0) -> Dict[str, Any]:
        """
        Assess and apply appropriate penalty based on IBJJF escalation rules
        """
        try:
            if fighter_number not in [1, 2]:
                return {'error': 'Invalid fighter number'}
            
            record = self.fighter_records[fighter_number]
            
            # Check if fighter is already disqualified
            if record.disqualified:
                return {
                    'error': 'Fighter already disqualified',
                    'fighter_number': fighter_number
                }
            
            # Determine appropriate severity based on escalation rules
            severity = self.determine_penalty_severity(penalty_type, fighter_number)
            
            # Create penalty event
            penalty_event = PenaltyEvent(
                penalty_type=penalty_type,
                severity=severity,
                fighter_number=fighter_number,
                match_time_seconds=match_time_seconds,
                timestamp=datetime.now(),
                referee_id=referee_id,
                description=description,
                automatic=automatic,
                confidence=confidence,
                details={'escalation_step': self.get_escalation_step(penalty_type, fighter_number)}
            )
            
            # Apply the penalty
            result = self.apply_penalty(penalty_event)
            
            # Log to database
            if self.db_manager:
                self.log_penalty_to_database(penalty_event)
            
            # Send notifications
            self.send_penalty_notifications(penalty_event, result)
            
            # Check for match ending conditions
            if severity == PenaltySeverity.DISQUALIFICATION:
                self.handle_disqualification(fighter_number)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Penalty assessment error: {e}")
            return {'error': str(e)}
    
    def determine_penalty_severity(self, penalty_type: PenaltyType, fighter_number: int) -> PenaltySeverity:
        """
        Determine the appropriate penalty severity based on escalation rules
        """
        try:
            record = self.fighter_records[fighter_number]
            rules = self.penalty_rules[penalty_type]
            
            # Count existing penalties of this type
            type_warnings = len([p for p in record.warnings if p.penalty_type == penalty_type])
            type_penalties = len([p for p in record.penalties if p.penalty_type == penalty_type])
            
            # Check for immediate disqualification
            if rules['penalties_before_dq'] == 0:
                return PenaltySeverity.DISQUALIFICATION
            
            # Check if we should issue a penalty instead of warning
            if type_warnings >= rules['warnings_before_penalty']:
                # Check if this would cause disqualification
                if type_penalties >= rules['penalties_before_dq']:
                    return PenaltySeverity.DISQUALIFICATION
                else:
                    return PenaltySeverity.PENALTY
            else:
                return PenaltySeverity.WARNING
                
        except Exception as e:
            self.logger.error(f"Severity determination error: {e}")
            return PenaltySeverity.WARNING  # Default to warning
    
    def apply_penalty(self, penalty_event: PenaltyEvent) -> Dict[str, Any]:
        """
        Apply the penalty and update fighter record
        """
        try:
            record = self.fighter_records[penalty_event.fighter_number]
            
            # Add to appropriate list
            if penalty_event.severity == PenaltySeverity.WARNING:
                record.warnings.append(penalty_event)
                record.total_warnings += 1
                
                result = {
                    'action': 'warning_issued',
                    'penalty_type': penalty_event.penalty_type.value,
                    'fighter_number': penalty_event.fighter_number,
                    'total_warnings': record.total_warnings,
                    'message': f"Warning issued for {penalty_event.penalty_type.value}"
                }
                
            elif penalty_event.severity == PenaltySeverity.PENALTY:
                record.penalties.append(penalty_event)
                record.total_penalties += 1
                record.last_penalty_time = penalty_event.timestamp
                
                # Award advantage to opponent (IBJJF rule)
                opponent_fighter = 2 if penalty_event.fighter_number == 1 else 1
                self.award_advantage_for_penalty(opponent_fighter, penalty_event.match_time_seconds)
                
                result = {
                    'action': 'penalty_issued',
                    'penalty_type': penalty_event.penalty_type.value,
                    'fighter_number': penalty_event.fighter_number,
                    'total_penalties': record.total_penalties,
                    'opponent_awarded_advantage': True,
                    'opponent_fighter': opponent_fighter,
                    'message': f"Penalty issued for {penalty_event.penalty_type.value} - Opponent awarded advantage"
                }
                
            elif penalty_event.severity == PenaltySeverity.DISQUALIFICATION:
                record.disqualifications.append(penalty_event)
                record.disqualified = True
                
                result = {
                    'action': 'disqualification',
                    'penalty_type': penalty_event.penalty_type.value,
                    'fighter_number': penalty_event.fighter_number,
                    'match_ended': True,
                    'winner': 2 if penalty_event.fighter_number == 1 else 1,
                    'message': f"Fighter {penalty_event.fighter_number} disqualified for {penalty_event.penalty_type.value}"
                }
            
            result['penalty_details'] = {
                'description': penalty_event.description,
                'automatic': penalty_event.automatic,
                'confidence': penalty_event.confidence,
                'timestamp': penalty_event.timestamp.isoformat()
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Penalty application error: {e}")
            return {'error': str(e)}
    
    def award_advantage_for_penalty(self, fighter_number: int, match_time_seconds: int):
        """
        Award advantage to opponent when penalty is issued
        """
        try:
            if self.db_manager:
                # Update score in database
                self.db_manager.update_score(
                    match_id=getattr(self.db_manager, 'current_match_id', 'unknown'),
                    fighter_number=fighter_number,
                    points=0,
                    advantages=1,
                    penalties=0
                )
                
                # Log the advantage award
                self.db_manager.log_scoring_event(
                    match_id=getattr(self.db_manager, 'current_match_id', 'unknown'),
                    fighter_number=fighter_number,
                    event_type='advantage',
                    points_awarded=0,
                    match_time_seconds=match_time_seconds,
                    gesture_detected='penalty_advantage',
                    confidence=1.0,
                    notes=f"Advantage awarded due to opponent penalty"
                )
                
        except Exception as e:
            self.logger.error(f"Advantage award error: {e}")
    
    def handle_disqualification(self, fighter_number: int):
        """
        Handle fighter disqualification and end match
        """
        try:
            winner = 2 if fighter_number == 1 else 1
            
            # End the match
            self.match_state.end_match(f"Disqualification - Fighter {fighter_number}")
            
            # Send notifications
            if self.websocket_manager:
                self.websocket_manager.send_system_notification(
                    f"DISQUALIFICATION! Fighter {fighter_number} disqualified - Fighter {winner} wins",
                    "error"
                )
                
                self.websocket_manager.broadcast_match_state({
                    'state': 'match_ended',
                    'winner': f'fighter_{winner}',
                    'method': 'disqualification',
                    'disqualified_fighter': fighter_number
                })
            
            self.logger.info(f"Fighter {fighter_number} disqualified - Match ended")
            
        except Exception as e:
            self.logger.error(f"Disqualification handling error: {e}")
    
    def detect_automatic_penalties(self, 
                                 frame: Any, 
                                 match_time_seconds: int,
                                 fighter_positions: Dict,
                                 activity_data: Dict) -> List[Dict]:
        """
        Detect penalties that can be automatically identified
        """
        automatic_penalties = []
        
        try:
            current_time = datetime.now()
            
            # Detect stalling
            stalling_penalties = self.detect_stalling(match_time_seconds, activity_data, current_time)
            automatic_penalties.extend(stalling_penalties)
            
            # Detect lack of combativity
            combativity_penalties = self.detect_lack_of_combativity(activity_data, current_time)
            automatic_penalties.extend(combativity_penalties)
            
            # Detect boundary crossings (would need mat boundary detection)
            # boundary_penalties = self.detect_boundary_crossings(fighter_positions)
            # automatic_penalties.extend(boundary_penalties)
            
        except Exception as e:
            self.logger.error(f"Automatic penalty detection error: {e}")
        
        return automatic_penalties
    
    def detect_stalling(self, match_time_seconds: int, activity_data: Dict, current_time: datetime) -> List[Dict]:
        """
        Detect stalling behavior
        """
        penalties = []
        
        try:
            for fighter_num in [1, 2]:
                # Check if fighter has been inactive
                if f'fighter_{fighter_num}_activity' in activity_data:
                    activity_level = activity_data[f'fighter_{fighter_num}_activity']
                    
                    # Low activity threshold
                    if activity_level < 0.1:  # Very low activity
                        if self.stalling_start_times[fighter_num] is None:
                            self.stalling_start_times[fighter_num] = current_time
                        else:
                            stall_duration = (current_time - self.stalling_start_times[fighter_num]).total_seconds()
                            
                            if stall_duration >= self.stalling_threshold_seconds:
                                # Issue stalling penalty
                                penalty_result = self.assess_penalty(
                                    PenaltyType.STALLING,
                                    fighter_num,
                                    match_time_seconds,
                                    f"Stalling detected - {stall_duration:.1f} seconds of inactivity",
                                    automatic=True,
                                    confidence=0.8
                                )
                                
                                if 'error' not in penalty_result:
                                    penalties.append(penalty_result)
                                
                                # Reset stalling timer
                                self.stalling_start_times[fighter_num] = None
                    else:
                        # Reset stalling timer if activity resumed
                        self.stalling_start_times[fighter_num] = None
                        
        except Exception as e:
            self.logger.error(f"Stalling detection error: {e}")
        
        return penalties
    
    def detect_lack_of_combativity(self, activity_data: Dict, current_time: datetime) -> List[Dict]:
        """
        Detect lack of combativity from both fighters
        """
        penalties = []
        
        try:
            # Check overall match activity
            total_activity = 0
            active_fighters = 0
            
            for fighter_num in [1, 2]:
                if f'fighter_{fighter_num}_activity' in activity_data:
                    activity_level = activity_data[f'fighter_{fighter_num}_activity']
                    total_activity += activity_level
                    if activity_level > 0.05:
                        active_fighters += 1
            
            # If both fighters are inactive
            if active_fighters == 0 and total_activity < 0.1:
                # Check how long this has been going on
                time_since_activity = min(
                    (current_time - self.last_activity_time[1]).total_seconds(),
                    (current_time - self.last_activity_time[2]).total_seconds()
                )
                
                if time_since_activity >= self.combativity_threshold_seconds:
                    # Issue lack of combativity to both fighters
                    for fighter_num in [1, 2]:
                        penalty_result = self.assess_penalty(
                            PenaltyType.LACK_OF_COMBATIVITY,
                            fighter_num,
                            0,  # Current match time would be passed in
                            f"Lack of combativity - {time_since_activity:.1f} seconds without engagement",
                            automatic=True,
                            confidence=0.7
                        )
                        
                        if 'error' not in penalty_result:
                            penalties.append(penalty_result)
                    
                    # Reset activity timers
                    self.last_activity_time[1] = current_time
                    self.last_activity_time[2] = current_time
            
        except Exception as e:
            self.logger.error(f"Combativity detection error: {e}")
        
        return penalties
    
    def get_escalation_step(self, penalty_type: PenaltyType, fighter_number: int) -> str:
        """
        Get description of current escalation step
        """
        try:
            record = self.fighter_records[fighter_number]
            rules = self.penalty_rules[penalty_type]
            
            type_warnings = len([p for p in record.warnings if p.penalty_type == penalty_type])
            type_penalties = len([p for p in record.penalties if p.penalty_type == penalty_type])
            
            if type_warnings == 0 and type_penalties == 0:
                return "First offense"
            elif type_warnings < rules['warnings_before_penalty']:
                return f"Warning {type_warnings + 1} of {rules['warnings_before_penalty']}"
            elif type_penalties < rules['penalties_before_dq']:
                return f"Penalty {type_penalties + 1} of {rules['penalties_before_dq']}"
            else:
                return "Final warning - next offense will result in disqualification"
                
        except Exception as e:
            self.logger.error(f"Escalation step error: {e}")
            return "Unknown step"
    
    def log_penalty_to_database(self, penalty_event: PenaltyEvent):
        """
        Log penalty event to database
        """
        try:
            if not self.db_manager:
                return
            
            # Update fighter penalties in scores table
            if penalty_event.severity == PenaltySeverity.PENALTY:
                self.db_manager.update_score(
                    match_id=getattr(self.db_manager, 'current_match_id', 'unknown'),
                    fighter_number=penalty_event.fighter_number,
                    points=0,
                    advantages=0,
                    penalties=1
                )
            
            # Log the penalty event
            self.db_manager.log_scoring_event(
                match_id=getattr(self.db_manager, 'current_match_id', 'unknown'),
                fighter_number=penalty_event.fighter_number,
                event_type=penalty_event.severity.value,
                points_awarded=0,
                match_time_seconds=penalty_event.match_time_seconds,
                gesture_detected=penalty_event.penalty_type.value,
                confidence=penalty_event.confidence,
                referee_id=penalty_event.referee_id,
                notes=f"{penalty_event.description} ({'Automatic' if penalty_event.automatic else 'Manual'})"
            )
            
        except Exception as e:
            self.logger.error(f"Database logging error: {e}")
    
    def send_penalty_notifications(self, penalty_event: PenaltyEvent, result: Dict):
        """
        Send penalty notifications via WebSocket
        """
        try:
            if not self.websocket_manager:
                return
            
            # Determine notification type
            if penalty_event.severity == PenaltySeverity.WARNING:
                notification_type = "warning"
                message = f"WARNING: Fighter {penalty_event.fighter_number} - {penalty_event.penalty_type.value}"
            elif penalty_event.severity == PenaltySeverity.PENALTY:
                notification_type = "error"
                opponent = 2 if penalty_event.fighter_number == 1 else 1
                message = f"PENALTY: Fighter {penalty_event.fighter_number} - {penalty_event.penalty_type.value} (Fighter {opponent} awarded advantage)"
            else:  # Disqualification
                notification_type = "error"
                winner = 2 if penalty_event.fighter_number == 1 else 1
                message = f"DISQUALIFICATION: Fighter {penalty_event.fighter_number} - Fighter {winner} WINS"
            
            self.websocket_manager.send_system_notification(message, notification_type)
            
            # Send detailed penalty info to referees
            penalty_detail = {
                'type': 'penalty_issued',
                'penalty_event': {
                    'penalty_type': penalty_event.penalty_type.value,
                    'severity': penalty_event.severity.value,
                    'fighter_number': penalty_event.fighter_number,
                    'description': penalty_event.description,
                    'automatic': penalty_event.automatic,
                    'confidence': penalty_event.confidence,
                    'timestamp': penalty_event.timestamp.isoformat()
                },
                'result': result
            }
            
            self.websocket_manager.socketio.emit('penalty_update', penalty_detail, room='referees')
            
        except Exception as e:
            self.logger.error(f"Notification error: {e}")
    
    def get_fighter_penalty_summary(self, fighter_number: int) -> Dict:
        """
        Get penalty summary for a fighter
        """
        try:
            if fighter_number not in [1, 2]:
                return {'error': 'Invalid fighter number'}
            
            record = self.fighter_records[fighter_number]
            
            return {
                'fighter_number': fighter_number,
                'total_warnings': record.total_warnings,
                'total_penalties': record.total_penalties,
                'disqualified': record.disqualified,
                'last_penalty_time': record.last_penalty_time.isoformat() if record.last_penalty_time else None,
                'recent_penalties': [
                    {
                        'type': p.penalty_type.value,
                        'severity': p.severity.value,
                        'time': p.timestamp.isoformat(),
                        'description': p.description
                    }
                    for p in (record.warnings + record.penalties + record.disqualifications)[-5:]  # Last 5
                ]
            }
            
        except Exception as e:
            self.logger.error(f"Penalty summary error: {e}")
            return {'error': str(e)}
    
    def get_match_penalty_summary(self) -> Dict:
        """
        Get penalty summary for entire match
        """
        try:
            return {
                'fighter_1': self.get_fighter_penalty_summary(1),
                'fighter_2': self.get_fighter_penalty_summary(2),
                'match_status': {
                    'any_disqualifications': any(record.disqualified for record in self.fighter_records.values()),
                    'total_penalties_issued': sum(record.total_penalties for record in self.fighter_records.values()),
                    'total_warnings_issued': sum(record.total_warnings for record in self.fighter_records.values())
                }
            }
            
        except Exception as e:
            self.logger.error(f"Match penalty summary error: {e}")
            return {'error': str(e)}
    
    def reset_penalties(self):
        """
        Reset all penalty tracking (for new match)
        """
        try:
            self.fighter_records = {
                1: FighterPenaltyRecord(fighter_number=1, warnings=[], penalties=[], disqualifications=[]),
                2: FighterPenaltyRecord(fighter_number=2, warnings=[], penalties=[], disqualifications=[])
            }
            
            self.stalling_start_times = {1: None, 2: None}
            self.boundary_warnings = {1: 0, 2: 0}
            self.last_activity_time = {1: datetime.now(), 2: datetime.now()}
            
            self.logger.info("Penalty system reset for new match")
            
        except Exception as e:
            self.logger.error(f"Penalty reset error: {e}")