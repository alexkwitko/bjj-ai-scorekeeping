"""
Fallback Manual Override Modes
Provides manual controls when automated systems fail
"""

import time
import json
import logging
from enum import Enum
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
from datetime import datetime
import threading

class FallbackReason(Enum):
    """Reasons for fallback activation"""
    LOW_CONFIDENCE = "low_confidence"
    DETECTION_FAILURE = "detection_failure"
    SYSTEM_ERROR = "system_error"
    MANUAL_REQUEST = "manual_request"
    NETWORK_ISSUE = "network_issue"
    MODEL_UNAVAILABLE = "model_unavailable"
    CAMERA_FAILURE = "camera_failure"

class OperationMode(Enum):
    """System operation modes"""
    AUTOMATIC = "automatic"
    ASSISTED = "assisted"  # AI suggests, human confirms
    MANUAL = "manual"      # Full manual control
    EMERGENCY = "emergency"  # Minimal functionality

@dataclass
class FallbackEvent:
    """Record of a fallback event"""
    timestamp: str
    reason: FallbackReason
    from_mode: OperationMode
    to_mode: OperationMode
    component: str
    description: str
    auto_recovery: bool = False
    recovery_time: Optional[float] = None

class ManualOverrideSystem:
    """
    Comprehensive manual override system
    Provides fallback controls when AI systems fail
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Current operating mode
        self.current_mode = OperationMode.AUTOMATIC
        self.previous_mode = None
        
        # Fallback thresholds
        self.confidence_threshold = 0.7
        self.failure_count_threshold = 3
        self.auto_recovery_timeout = 300  # 5 minutes
        
        # System state
        self.component_modes = {
            'hand_detection': OperationMode.AUTOMATIC,
            'pose_detection': OperationMode.AUTOMATIC,
            'gesture_recognition': OperationMode.AUTOMATIC,
            'scoring_system': OperationMode.AUTOMATIC,
            'timing_system': OperationMode.AUTOMATIC
        }
        
        # Failure tracking
        self.failure_counts = {component: 0 for component in self.component_modes}
        self.last_failures = {component: None for component in self.component_modes}
        
        # Fallback event history
        self.fallback_history = []
        
        # Manual override functions
        self.override_functions = {}
        self.recovery_functions = {}
        
        # Manual controls state
        self.manual_controls = {
            'score_fighter1': 0,
            'score_fighter2': 0,
            'advantages_fighter1': 0,
            'advantages_fighter2': 0,
            'penalties_fighter1': 0,
            'penalties_fighter2': 0,
            'timer_running': False,
            'timer_value': 300,  # 5 minutes default
            'last_gesture': None,
            'match_state': 'not_started'
        }
        
        # Setup recovery monitoring
        self.recovery_thread = threading.Thread(target=self._recovery_monitor, daemon=True)
        self.recovery_thread.start()
        
        self.logger.info("Manual override system initialized")
    
    def register_override_function(self, component: str, function: Callable):
        """Register a manual override function for a component"""
        self.override_functions[component] = function
        self.logger.info(f"Registered override function for {component}")
    
    def register_recovery_function(self, component: str, function: Callable):
        """Register a recovery test function for a component"""
        self.recovery_functions[component] = function
        self.logger.info(f"Registered recovery function for {component}")
    
    def trigger_fallback(self, component: str, reason: FallbackReason, 
                        target_mode: OperationMode = None) -> Dict:
        """
        Trigger fallback mode for a component
        
        Args:
            component: Component name
            reason: Reason for fallback
            target_mode: Desired fallback mode (auto-determined if None)
            
        Returns:
            Fallback activation result
        """
        
        if component not in self.component_modes:
            return {'success': False, 'error': f'Unknown component: {component}'}
        
        current_component_mode = self.component_modes[component]
        
        # Determine target mode if not specified
        if target_mode is None:
            target_mode = self._determine_fallback_mode(component, reason)
        
        # Record fallback event
        fallback_event = FallbackEvent(
            timestamp=datetime.now().isoformat(),
            reason=reason,
            from_mode=current_component_mode,
            to_mode=target_mode,
            component=component,
            description=self._get_fallback_description(component, reason, target_mode)
        )
        
        self.fallback_history.append(fallback_event)
        
        # Update component mode
        self.component_modes[component] = target_mode
        
        # Update overall system mode
        self._update_system_mode()
        
        # Execute fallback actions
        fallback_result = self._execute_fallback_actions(component, target_mode)
        
        # Log event
        self.logger.warning(f"Fallback activated: {component} -> {target_mode.value} ({reason.value})")
        
        return {
            'success': True,
            'component': component,
            'from_mode': current_component_mode.value,
            'to_mode': target_mode.value,
            'reason': reason.value,
            'description': fallback_event.description,
            'actions_taken': fallback_result
        }
    
    def manual_score_adjustment(self, fighter: str, adjustment_type: str, 
                               value: int = 1, reason: str = "manual_override") -> Dict:
        """
        Manually adjust scores when automatic system fails
        
        Args:
            fighter: 'fighter1' or 'fighter2'
            adjustment_type: 'points', 'advantages', 'penalties'
            value: Adjustment value
            reason: Reason for manual adjustment
        """
        
        if fighter not in ['fighter1', 'fighter2']:
            return {'success': False, 'error': 'Invalid fighter identifier'}
        
        if adjustment_type not in ['points', 'advantages', 'penalties']:
            return {'success': False, 'error': 'Invalid adjustment type'}
        
        # Apply adjustment
        key = f"{adjustment_type}_{fighter}"
        if key in self.manual_controls:
            old_value = self.manual_controls[key]
            self.manual_controls[key] = max(0, old_value + value)
            new_value = self.manual_controls[key]
            
            # Log manual adjustment
            self.logger.info(f"Manual score adjustment: {fighter} {adjustment_type} {old_value} -> {new_value} ({reason})")
            
            return {
                'success': True,
                'fighter': fighter,
                'adjustment_type': adjustment_type,
                'old_value': old_value,
                'new_value': new_value,
                'change': value,
                'reason': reason,
                'timestamp': datetime.now().isoformat()
            }
        else:
            return {'success': False, 'error': 'Invalid adjustment key'}
    
    def manual_timer_control(self, action: str, value: Optional[int] = None) -> Dict:
        """
        Manual timer control when automatic timing fails
        
        Args:
            action: 'start', 'pause', 'resume', 'stop', 'reset', 'set'
            value: Timer value in seconds (for 'set' action)
        """
        
        old_running = self.manual_controls['timer_running']
        old_value = self.manual_controls['timer_value']
        
        if action == 'start':
            self.manual_controls['timer_running'] = True
            self.manual_controls['match_state'] = 'fighting'
            
        elif action == 'pause':
            self.manual_controls['timer_running'] = False
            self.manual_controls['match_state'] = 'paused'
            
        elif action == 'resume':
            self.manual_controls['timer_running'] = True
            self.manual_controls['match_state'] = 'fighting'
            
        elif action == 'stop':
            self.manual_controls['timer_running'] = False
            self.manual_controls['match_state'] = 'finished'
            
        elif action == 'reset':
            self.manual_controls['timer_running'] = False
            self.manual_controls['timer_value'] = 300  # Reset to 5 minutes
            self.manual_controls['match_state'] = 'not_started'
            
        elif action == 'set' and value is not None:
            self.manual_controls['timer_value'] = max(0, value)
            
        else:
            return {'success': False, 'error': f'Invalid timer action: {action}'}
        
        self.logger.info(f"Manual timer control: {action} (was running: {old_running}, value: {old_value})")
        
        return {
            'success': True,
            'action': action,
            'timer_running': self.manual_controls['timer_running'],
            'timer_value': self.manual_controls['timer_value'],
            'match_state': self.manual_controls['match_state'],
            'timestamp': datetime.now().isoformat()
        }
    
    def manual_gesture_input(self, gesture_type: str, fighter: str, 
                           confidence: float = 1.0, timestamp: str = None) -> Dict:
        """
        Manually input gesture when detection fails
        
        Args:
            gesture_type: IBJJF gesture type
            fighter: 'fighter1' or 'fighter2'  
            confidence: Confidence level (1.0 for manual input)
            timestamp: Event timestamp (current time if None)
        """
        
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        # Validate gesture type
        valid_gestures = [
            '2_points', '3_points', '4_points', 'advantage',
            'penalty_1_warning', 'penalty_2', 'penalty_3', 'penalty_4_dq',
            'start_combate', 'stop_parou', 'declare_winner', 'end_of_match'
        ]
        
        if gesture_type not in valid_gestures:
            return {'success': False, 'error': f'Invalid gesture type: {gesture_type}'}
        
        if fighter not in ['fighter1', 'fighter2']:
            return {'success': False, 'error': f'Invalid fighter: {fighter}'}
        
        # Apply gesture effects
        result = self._apply_manual_gesture(gesture_type, fighter)
        
        # Record gesture
        self.manual_controls['last_gesture'] = {
            'type': gesture_type,
            'fighter': fighter,
            'timestamp': timestamp,
            'confidence': confidence,
            'source': 'manual_input'
        }
        
        self.logger.info(f"Manual gesture input: {gesture_type} for {fighter}")
        
        return {
            'success': True,
            'gesture_type': gesture_type,
            'fighter': fighter,
            'confidence': confidence,
            'timestamp': timestamp,
            'effects': result,
            'current_scores': {
                'fighter1': {
                    'points': self.manual_controls['score_fighter1'],
                    'advantages': self.manual_controls['advantages_fighter1'],
                    'penalties': self.manual_controls['penalties_fighter1']
                },
                'fighter2': {
                    'points': self.manual_controls['score_fighter2'],
                    'advantages': self.manual_controls['advantages_fighter2'],
                    'penalties': self.manual_controls['penalties_fighter2']
                }
            }
        }
    
    def emergency_mode_activation(self, reason: str = "system_failure") -> Dict:
        """
        Activate emergency mode - minimal manual functionality only
        """
        
        self.previous_mode = self.current_mode
        self.current_mode = OperationMode.EMERGENCY
        
        # Set all components to manual
        for component in self.component_modes:
            self.component_modes[component] = OperationMode.MANUAL
        
        # Record emergency activation
        emergency_event = FallbackEvent(
            timestamp=datetime.now().isoformat(),
            reason=FallbackReason.SYSTEM_ERROR,
            from_mode=self.previous_mode,
            to_mode=OperationMode.EMERGENCY,
            component='system',
            description=f"Emergency mode activated: {reason}"
        )
        
        self.fallback_history.append(emergency_event)
        
        self.logger.critical(f"EMERGENCY MODE ACTIVATED: {reason}")
        
        return {
            'success': True,
            'mode': 'emergency',
            'reason': reason,
            'available_functions': [
                'manual_score_adjustment',
                'manual_timer_control', 
                'manual_gesture_input',
                'get_current_state',
                'exit_emergency_mode'
            ],
            'warning': 'Only essential manual controls available'
        }
    
    def exit_emergency_mode(self, target_mode: OperationMode = OperationMode.ASSISTED) -> Dict:
        """Exit emergency mode and restore partial functionality"""
        
        if self.current_mode != OperationMode.EMERGENCY:
            return {'success': False, 'error': 'Not in emergency mode'}
        
        # Restore to target mode
        old_mode = self.current_mode
        self.current_mode = target_mode
        
        # Test system components before restoration
        restoration_results = {}
        
        for component in self.component_modes:
            if component in self.recovery_functions:
                try:
                    test_result = self.recovery_functions[component]()
                    if test_result.get('success', False):
                        self.component_modes[component] = target_mode
                        restoration_results[component] = 'restored'
                    else:
                        self.component_modes[component] = OperationMode.MANUAL
                        restoration_results[component] = 'manual_only'
                except Exception as e:
                    self.component_modes[component] = OperationMode.MANUAL
                    restoration_results[component] = f'error: {str(e)}'
            else:
                self.component_modes[component] = OperationMode.MANUAL
                restoration_results[component] = 'no_test_available'
        
        self.logger.info(f"Exited emergency mode: {old_mode.value} -> {target_mode.value}")
        
        return {
            'success': True,
            'from_mode': old_mode.value,
            'to_mode': target_mode.value,
            'component_restoration': restoration_results,
            'warning': 'Some components may still be in manual mode'
        }
    
    def get_current_state(self) -> Dict:
        """Get current system state and manual controls"""
        
        return {
            'system_mode': self.current_mode.value,
            'component_modes': {k: v.value for k, v in self.component_modes.items()},
            'manual_controls': self.manual_controls.copy(),
            'failure_counts': self.failure_counts.copy(),
            'recent_fallbacks': [
                {
                    'timestamp': event.timestamp,
                    'component': event.component,
                    'reason': event.reason.value,
                    'from_mode': event.from_mode.value,
                    'to_mode': event.to_mode.value,
                    'description': event.description
                }
                for event in self.fallback_history[-10:]  # Last 10 events
            ],
            'available_actions': self._get_available_actions()
        }
    
    def reset_scores(self) -> Dict:
        """Reset all scores and match state"""
        
        old_controls = self.manual_controls.copy()
        
        self.manual_controls.update({
            'score_fighter1': 0,
            'score_fighter2': 0,
            'advantages_fighter1': 0,
            'advantages_fighter2': 0,
            'penalties_fighter1': 0,
            'penalties_fighter2': 0,
            'timer_running': False,
            'timer_value': 300,
            'last_gesture': None,
            'match_state': 'not_started'
        })
        
        self.logger.info("Manual controls reset")
        
        return {
            'success': True,
            'old_state': old_controls,
            'new_state': self.manual_controls.copy(),
            'timestamp': datetime.now().isoformat()
        }
    
    def attempt_component_recovery(self, component: str) -> Dict:
        """Attempt to recover a component from fallback mode"""
        
        if component not in self.component_modes:
            return {'success': False, 'error': f'Unknown component: {component}'}
        
        current_mode = self.component_modes[component]
        
        if current_mode == OperationMode.AUTOMATIC:
            return {'success': False, 'error': 'Component already in automatic mode'}
        
        # Test component functionality
        if component in self.recovery_functions:
            try:
                recovery_result = self.recovery_functions[component]()
                
                if recovery_result.get('success', False):
                    # Recovery successful
                    self.component_modes[component] = OperationMode.AUTOMATIC
                    self.failure_counts[component] = 0
                    
                    # Record recovery
                    recovery_event = FallbackEvent(
                        timestamp=datetime.now().isoformat(),
                        reason=FallbackReason.MANUAL_REQUEST,
                        from_mode=current_mode,
                        to_mode=OperationMode.AUTOMATIC,
                        component=component,
                        description=f"Manual recovery successful for {component}",
                        auto_recovery=False,
                        recovery_time=0.0
                    )
                    
                    self.fallback_history.append(recovery_event)
                    self._update_system_mode()
                    
                    self.logger.info(f"Component recovery successful: {component}")
                    
                    return {
                        'success': True,
                        'component': component,
                        'from_mode': current_mode.value,
                        'to_mode': OperationMode.AUTOMATIC.value,
                        'recovery_details': recovery_result
                    }
                else:
                    self.logger.warning(f"Component recovery failed: {component} - {recovery_result.get('error', 'Unknown error')}")
                    return {
                        'success': False,
                        'error': f"Recovery test failed: {recovery_result.get('error', 'Unknown error')}",
                        'component': component
                    }
                    
            except Exception as e:
                self.logger.error(f"Component recovery error: {component} - {str(e)}")
                return {
                    'success': False,
                    'error': f"Recovery test error: {str(e)}",
                    'component': component
                }
        else:
            return {
                'success': False,
                'error': f"No recovery function available for {component}",
                'component': component
            }
    
    def _determine_fallback_mode(self, component: str, reason: FallbackReason) -> OperationMode:
        """Determine appropriate fallback mode based on component and reason"""
        
        if reason == FallbackReason.SYSTEM_ERROR:
            return OperationMode.EMERGENCY
        elif reason in [FallbackReason.LOW_CONFIDENCE, FallbackReason.DETECTION_FAILURE]:
            return OperationMode.ASSISTED
        elif reason in [FallbackReason.MODEL_UNAVAILABLE, FallbackReason.CAMERA_FAILURE]:
            return OperationMode.MANUAL
        else:
            return OperationMode.ASSISTED
    
    def _update_system_mode(self):
        """Update overall system mode based on component modes"""
        
        component_modes = list(self.component_modes.values())
        
        if all(mode == OperationMode.AUTOMATIC for mode in component_modes):
            self.current_mode = OperationMode.AUTOMATIC
        elif all(mode == OperationMode.MANUAL for mode in component_modes):
            self.current_mode = OperationMode.MANUAL
        elif OperationMode.EMERGENCY in component_modes:
            self.current_mode = OperationMode.EMERGENCY
        else:
            self.current_mode = OperationMode.ASSISTED
    
    def _execute_fallback_actions(self, component: str, target_mode: OperationMode) -> List[str]:
        """Execute component-specific fallback actions"""
        
        actions = []
        
        if component in self.override_functions:
            try:
                override_result = self.override_functions[component](target_mode)
                actions.append(f"Override function executed: {override_result}")
            except Exception as e:
                actions.append(f"Override function error: {str(e)}")
        
        # Component-specific actions
        if component == 'gesture_recognition' and target_mode == OperationMode.MANUAL:
            actions.append("Gesture recognition disabled - manual input required")
        elif component == 'scoring_system' and target_mode != OperationMode.AUTOMATIC:
            actions.append("Score tracking switched to manual mode")
        elif component == 'timing_system' and target_mode != OperationMode.AUTOMATIC:
            actions.append("Timer switched to manual control")
        
        return actions
    
    def _apply_manual_gesture(self, gesture_type: str, fighter: str) -> Dict:
        """Apply effects of a manually input gesture"""
        
        effects = {}
        
        if gesture_type == '2_points':
            self.manual_controls[f'score_{fighter}'] += 2
            effects['points_awarded'] = 2
            
        elif gesture_type == '3_points':
            self.manual_controls[f'score_{fighter}'] += 3
            effects['points_awarded'] = 3
            
        elif gesture_type == '4_points':
            self.manual_controls[f'score_{fighter}'] += 4
            effects['points_awarded'] = 4
            
        elif gesture_type == 'advantage':
            self.manual_controls[f'advantages_{fighter}'] += 1
            effects['advantages_awarded'] = 1
            
        elif gesture_type.startswith('penalty'):
            self.manual_controls[f'penalties_{fighter}'] += 1
            penalty_num = self.manual_controls[f'penalties_{fighter}']
            effects['penalties_given'] = penalty_num
            
            # Apply IBJJF penalty consequences
            opponent = 'fighter2' if fighter == 'fighter1' else 'fighter1'
            
            if penalty_num == 2:
                self.manual_controls[f'advantages_{opponent}'] += 1
                effects['opponent_advantage'] = 1
            elif penalty_num == 3:
                self.manual_controls[f'score_{opponent}'] += 2
                effects['opponent_points'] = 2
            elif penalty_num >= 4:
                effects['disqualification'] = True
                self.manual_controls['match_state'] = 'finished'
        
        elif gesture_type == 'start_combate':
            self.manual_controls['timer_running'] = True
            self.manual_controls['match_state'] = 'fighting'
            effects['match_started'] = True
            
        elif gesture_type == 'stop_parou':
            self.manual_controls['timer_running'] = False
            self.manual_controls['match_state'] = 'paused'
            effects['match_paused'] = True
            
        elif gesture_type == 'end_of_match':
            self.manual_controls['timer_running'] = False
            self.manual_controls['match_state'] = 'finished'
            effects['match_ended'] = True
        
        return effects
    
    def _get_fallback_description(self, component: str, reason: FallbackReason, 
                                 target_mode: OperationMode) -> str:
        """Generate description for fallback event"""
        
        return f"Component '{component}' switched to {target_mode.value} mode due to {reason.value}"
    
    def _get_available_actions(self) -> List[str]:
        """Get list of available actions based on current mode"""
        
        actions = ['get_current_state', 'reset_scores']
        
        if self.current_mode != OperationMode.AUTOMATIC:
            actions.extend([
                'manual_score_adjustment',
                'manual_timer_control',
                'manual_gesture_input'
            ])
        
        if self.current_mode == OperationMode.EMERGENCY:
            actions.append('exit_emergency_mode')
        else:
            actions.extend([
                'emergency_mode_activation',
                'attempt_component_recovery'
            ])
        
        return actions
    
    def _recovery_monitor(self):
        """Background thread to monitor for automatic recovery opportunities"""
        
        while True:
            try:
                # Check each component for potential recovery
                for component, mode in self.component_modes.items():
                    if mode != OperationMode.AUTOMATIC and component in self.recovery_functions:
                        
                        # Only attempt recovery if enough time has passed since last failure
                        if (self.last_failures[component] and 
                            time.time() - self.last_failures[component] > self.auto_recovery_timeout):
                            
                            try:
                                recovery_result = self.recovery_functions[component]()
                                
                                if recovery_result.get('success', False):
                                    # Auto-recovery successful
                                    start_time = time.time()
                                    self.component_modes[component] = OperationMode.AUTOMATIC
                                    self.failure_counts[component] = 0
                                    recovery_time = time.time() - start_time
                                    
                                    # Record auto-recovery
                                    recovery_event = FallbackEvent(
                                        timestamp=datetime.now().isoformat(),
                                        reason=FallbackReason.MANUAL_REQUEST,
                                        from_mode=mode,
                                        to_mode=OperationMode.AUTOMATIC,
                                        component=component,
                                        description=f"Automatic recovery successful for {component}",
                                        auto_recovery=True,
                                        recovery_time=recovery_time
                                    )
                                    
                                    self.fallback_history.append(recovery_event)
                                    self._update_system_mode()
                                    
                                    self.logger.info(f"Automatic recovery successful: {component}")
                                    
                            except Exception as e:
                                self.logger.debug(f"Auto-recovery test failed for {component}: {e}")
                
                time.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Recovery monitor error: {e}")
                time.sleep(60)

# Global fallback system
fallback_system = ManualOverrideSystem()