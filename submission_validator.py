#!/usr/bin/env python3
"""
Submission Validation System
Validates detected submissions against IBJJF rules and referee confirmation
"""

import time
import threading
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import json
import logging
from datetime import datetime, timedelta
import numpy as np

class ValidationResult(Enum):
    VALID = "valid"
    INVALID = "invalid"
    REQUIRES_CONFIRMATION = "requires_confirmation"
    PENDING = "pending"

class ValidationReason(Enum):
    # Valid reasons
    CLEAR_TAP_OUT = "clear_tap_out"
    REFEREE_STOPPAGE = "referee_stoppage"
    VERBAL_TAP = "verbal_tap"
    TECHNICAL_SUBMISSION = "technical_submission"
    
    # Invalid reasons
    INSUFFICIENT_DURATION = "insufficient_duration"
    LOW_CONFIDENCE = "low_confidence"
    ILLEGAL_TECHNIQUE = "illegal_technique"
    DEFENSIVE_POSITION = "defensive_position"
    FALSE_POSITIVE = "false_positive"
    
    # Requires confirmation
    AMBIGUOUS_TAP = "ambiguous_tap"
    DISPUTED_SUBMISSION = "disputed_submission"
    UNCLEAR_TECHNIQUE = "unclear_technique"

@dataclass
class ValidationCriteria:
    minimum_confidence: float = 0.75
    minimum_duration: float = 1.0  # seconds
    require_referee_confirmation: bool = False
    allow_verbal_taps: bool = True
    require_multiple_angles: bool = False
    temporal_consistency_required: bool = True

@dataclass
class SubmissionValidation:
    submission_id: str
    result: ValidationResult
    confidence: float
    reasons: List[ValidationReason]
    timestamp: float
    validator_notes: str = ""
    referee_confirmed: bool = False
    review_required: bool = False
    additional_data: Dict[str, Any] = field(default_factory=dict)

class SubmissionValidator:
    """Advanced submission validation system"""
    
    def __init__(self):
        # Validation criteria for different submission types
        self.validation_criteria = {
            'choke': ValidationCriteria(
                minimum_confidence=0.80,
                minimum_duration=2.0,
                require_referee_confirmation=True
            ),
            'armbar': ValidationCriteria(
                minimum_confidence=0.75,
                minimum_duration=1.5,
                require_referee_confirmation=True
            ),
            'leg_lock': ValidationCriteria(
                minimum_confidence=0.85,
                minimum_duration=0.5,  # Leg locks can be fast
                require_referee_confirmation=True
            ),
            'kimura': ValidationCriteria(
                minimum_confidence=0.75,
                minimum_duration=2.0,
                require_referee_confirmation=True
            ),
            'triangle': ValidationCriteria(
                minimum_confidence=0.80,
                minimum_duration=3.0,
                require_referee_confirmation=True
            ),
            'tap_out': ValidationCriteria(
                minimum_confidence=0.90,
                minimum_duration=0.5,
                temporal_consistency_required=True
            ),
            'verbal_tap': ValidationCriteria(
                minimum_confidence=0.95,
                minimum_duration=0.0,
                require_referee_confirmation=True,
                allow_verbal_taps=True
            )
        }
        
        # Validation history
        self.validation_history = deque(maxlen=1000)
        self.pending_validations = {}
        
        # IBJJF rules compliance
        self.ibjjf_rules = self._initialize_ibjjf_rules()
        
        # Statistics
        self.total_validations = 0
        self.valid_submissions = 0
        self.invalid_submissions = 0
        self.pending_submissions = 0
        
        self.logger = logging.getLogger(__name__)
    
    def _initialize_ibjjf_rules(self) -> Dict[str, Any]:
        """Initialize IBJJF submission rules"""
        return {
            'legal_submissions': {
                'chokes': ['rear_naked_choke', 'triangle', 'guillotine', 'bow_and_arrow', 'cross_collar'],
                'joint_locks': ['armbar', 'kimura', 'americana', 'omoplata', 'shoulder_lock'],
                'leg_locks': {
                    'white_belt': [],  # No leg locks for white belts
                    'blue_belt': ['straight_ankle_lock'],
                    'purple_belt': ['straight_ankle_lock', 'toe_hold'],
                    'brown_belt': ['straight_ankle_lock', 'toe_hold', 'knee_bar'],
                    'black_belt': ['all_leg_locks']
                }
            },
            'illegal_submissions': {
                'all_belts': ['neck_cranks', 'spinal_locks', 'small_joint_manipulation'],
                'white_belt': ['leg_locks', 'heel_hooks', 'knee_bars', 'toe_holds'],
                'blue_belt': ['heel_hooks', 'knee_bars'],
                'purple_belt': ['heel_hooks'],
                'brown_belt': [],
                'black_belt': []
            },
            'tap_out_rules': {
                'valid_taps': ['hand_tap', 'foot_tap', 'verbal_tap'],
                'minimum_taps': 3,  # Minimum number of taps required
                'tap_intensity_threshold': 0.7,
                'verbal_tap_requires_referee': True
            }
        }
    
    def validate_submission(self, submission_event, match_context: Dict[str, Any] = None) -> SubmissionValidation:
        """Validate a submission event"""
        submission_id = f"{submission_event.fighter_id}_{submission_event.category.value}_{submission_event.timestamp}"
        
        try:
            # Get validation criteria for this submission type
            criteria = self.validation_criteria.get(
                submission_event.category.value, 
                ValidationCriteria()
            )
            
            # Perform validation checks
            validation_result = self._perform_validation_checks(submission_event, criteria, match_context)
            
            # Create validation record
            validation = SubmissionValidation(
                submission_id=submission_id,
                result=validation_result['result'],
                confidence=validation_result['confidence'],
                reasons=validation_result['reasons'],
                timestamp=time.time(),
                validator_notes=validation_result.get('notes', ''),
                referee_confirmed=submission_event.referee_confirmed,
                review_required=validation_result.get('review_required', False),
                additional_data=validation_result.get('additional_data', {})
            )
            
            # Store validation
            self.validation_history.append(validation)
            self.total_validations += 1
            
            # Update statistics
            if validation.result == ValidationResult.VALID:
                self.valid_submissions += 1
            elif validation.result == ValidationResult.INVALID:
                self.invalid_submissions += 1
            elif validation.result == ValidationResult.PENDING:
                self.pending_submissions += 1
                self.pending_validations[submission_id] = validation
            
            self.logger.info(f"Validated submission {submission_id}: {validation.result.value}")
            
            return validation
            
        except Exception as e:
            self.logger.error(f"Error validating submission: {e}")
            
            # Return invalid validation on error
            return SubmissionValidation(
                submission_id=submission_id,
                result=ValidationResult.INVALID,
                confidence=0.0,
                reasons=[ValidationReason.FALSE_POSITIVE],
                timestamp=time.time(),
                validator_notes=f"Validation error: {str(e)}"
            )
    
    def _perform_validation_checks(self, submission_event, criteria: ValidationCriteria, match_context: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comprehensive validation checks"""
        reasons = []
        confidence = submission_event.confidence
        notes = ""
        review_required = False
        additional_data = {}
        
        # 1. Confidence check
        if confidence < criteria.minimum_confidence:
            reasons.append(ValidationReason.LOW_CONFIDENCE)
            notes += f"Confidence {confidence:.2f} below threshold {criteria.minimum_confidence}. "
        
        # 2. Duration check
        if submission_event.duration < criteria.minimum_duration:
            reasons.append(ValidationReason.INSUFFICIENT_DURATION)
            notes += f"Duration {submission_event.duration:.1f}s below minimum {criteria.minimum_duration}s. "
        
        # 3. IBJJF legality check
        legality_check = self._check_ibjjf_legality(submission_event, match_context)
        if not legality_check['legal']:
            reasons.append(ValidationReason.ILLEGAL_TECHNIQUE)
            notes += f"Illegal technique: {legality_check['reason']}. "
        
        # 4. Tap-out specific validation
        if submission_event.category.value == 'tap_out':
            tap_validation = self._validate_tap_out(submission_event)
            if not tap_validation['valid']:
                reasons.extend(tap_validation['reasons'])
                notes += tap_validation['notes']
        
        # 5. Referee confirmation check
        if criteria.require_referee_confirmation and not submission_event.referee_confirmed:
            reasons.append(ValidationReason.AMBIGUOUS_TAP)
            notes += "Requires referee confirmation. "
            review_required = True
        
        # 6. Temporal consistency check
        if criteria.temporal_consistency_required:
            consistency_check = self._check_temporal_consistency(submission_event)
            if not consistency_check['consistent']:
                reasons.append(ValidationReason.FALSE_POSITIVE)
                notes += f"Temporal inconsistency: {consistency_check['reason']}. "
        
        # 7. Position validation
        position_check = self._validate_submission_position(submission_event)
        if not position_check['valid']:
            reasons.append(ValidationReason.DEFENSIVE_POSITION)
            notes += f"Invalid position: {position_check['reason']}. "
        
        # 8. Multiple angle validation (if required)
        if criteria.require_multiple_angles:
            angle_validation = self._validate_multiple_angles(submission_event)
            if not angle_validation['valid']:
                reasons.append(ValidationReason.UNCLEAR_TECHNIQUE)
                notes += "Multiple angles required for confirmation. "
                review_required = True
        
        # Determine overall result
        result = self._determine_validation_result(reasons, criteria, submission_event)
        
        # Adjust confidence based on validation results
        final_confidence = self._calculate_final_confidence(confidence, reasons, criteria)
        
        return {
            'result': result,
            'confidence': final_confidence,
            'reasons': reasons,
            'notes': notes.strip(),
            'review_required': review_required,
            'additional_data': additional_data
        }
    
    def _check_ibjjf_legality(self, submission_event, match_context: Dict[str, Any]) -> Dict[str, Any]:
        """Check if submission technique is legal under IBJJF rules"""
        try:
            # Get fighter's belt level from match context
            belt_level = match_context.get('belt_level', 'white_belt') if match_context else 'white_belt'
            submission_type = submission_event.category.value
            technique_details = submission_event.additional_data.get('choke_type', '') or \
                             submission_event.additional_data.get('joint_lock_type', '')
            
            # Check against illegal submissions
            illegal_for_belt = self.ibjjf_rules['illegal_submissions'].get(belt_level, [])
            illegal_for_all = self.ibjjf_rules['illegal_submissions']['all_belts']
            
            if submission_type in illegal_for_all or technique_details in illegal_for_all:
                return {
                    'legal': False,
                    'reason': f'{submission_type} is illegal for all belt levels'
                }
            
            if submission_type in illegal_for_belt or technique_details in illegal_for_belt:
                return {
                    'legal': False,
                    'reason': f'{submission_type} is illegal for {belt_level}'
                }
            
            # Special handling for leg locks
            if submission_type == 'leg_lock':
                leg_lock_rules = self.ibjjf_rules['legal_submissions']['leg_locks']
                allowed_leg_locks = leg_lock_rules.get(belt_level, [])
                
                if not allowed_leg_locks or (technique_details and technique_details not in allowed_leg_locks):
                    return {
                        'legal': False,
                        'reason': f'Leg locks not allowed or {technique_details} not allowed for {belt_level}'
                    }
            
            return {'legal': True, 'reason': 'Technique is legal'}
            
        except Exception as e:
            self.logger.error(f"Error checking IBJJF legality: {e}")
            return {'legal': False, 'reason': f'Validation error: {str(e)}'}
    
    def _validate_tap_out(self, submission_event) -> Dict[str, Any]:
        """Validate tap-out specific requirements"""
        reasons = []
        notes = ""
        
        try:
            tap_type = submission_event.additional_data.get('tap_type', 'unknown')
            tap_rules = self.ibjjf_rules['tap_out_rules']
            
            # Check if tap type is valid
            if tap_type not in tap_rules['valid_taps']:
                reasons.append(ValidationReason.UNCLEAR_TECHNIQUE)
                notes += f"Unrecognized tap type: {tap_type}. "
            
            # Check tap intensity (if available)
            tap_intensity = submission_event.additional_data.get('tap_intensity', 0.0)
            if tap_intensity < tap_rules['tap_intensity_threshold']:
                reasons.append(ValidationReason.AMBIGUOUS_TAP)
                notes += f"Tap intensity {tap_intensity:.2f} below threshold. "
            
            # Check minimum number of taps (if available)
            tap_count = submission_event.additional_data.get('tap_count', 0)
            if tap_count > 0 and tap_count < tap_rules['minimum_taps']:
                reasons.append(ValidationReason.AMBIGUOUS_TAP)
                notes += f"Only {tap_count} taps detected, minimum {tap_rules['minimum_taps']} required. "
            
            # Verbal tap requires referee confirmation
            if tap_type == 'verbal_tap' and not submission_event.referee_confirmed:
                reasons.append(ValidationReason.REQUIRES_CONFIRMATION)
                notes += "Verbal tap requires referee confirmation. "
            
            return {
                'valid': len(reasons) == 0,
                'reasons': reasons,
                'notes': notes
            }
            
        except Exception as e:
            self.logger.error(f"Error validating tap-out: {e}")
            return {
                'valid': False,
                'reasons': [ValidationReason.FALSE_POSITIVE],
                'notes': f"Tap validation error: {str(e)}"
            }
    
    def _check_temporal_consistency(self, submission_event) -> Dict[str, Any]:
        """Check temporal consistency of submission detection"""
        try:
            # Check if similar submissions were detected recently
            recent_threshold = 5.0  # seconds
            current_time = submission_event.timestamp
            
            consistent_detections = 0
            total_recent_detections = 0
            
            for validation in reversed(self.validation_history):
                if current_time - validation.timestamp > recent_threshold:
                    break
                
                total_recent_detections += 1
                
                # Check for same category and fighter
                if hasattr(validation, 'submission_event'):
                    if (validation.submission_event.category == submission_event.category and
                        validation.submission_event.fighter_id == submission_event.fighter_id):
                        consistent_detections += 1
            
            # Calculate consistency ratio
            if total_recent_detections == 0:
                consistency_ratio = 1.0  # First detection, assume consistent
            else:
                consistency_ratio = consistent_detections / total_recent_detections
            
            # Consider consistent if >50% of recent detections are similar
            is_consistent = consistency_ratio > 0.5
            
            return {
                'consistent': is_consistent,
                'reason': f'Consistency ratio: {consistency_ratio:.2f}'
            }
            
        except Exception as e:
            self.logger.error(f"Error checking temporal consistency: {e}")
            return {
                'consistent': False,
                'reason': f'Consistency check error: {str(e)}'
            }
    
    def _validate_submission_position(self, submission_event) -> Dict[str, Any]:
        """Validate the position for the submission"""
        try:
            submission_type = submission_event.category.value
            body_parts = submission_event.body_parts_involved
            
            # Position requirements for different submissions
            position_requirements = {
                'choke': ['neck'],
                'armbar': ['arm', 'elbow'],
                'leg_lock': ['leg', 'ankle', 'knee'],
                'kimura': ['shoulder', 'arm'],
                'triangle': ['neck', 'legs'],
                'tap_out': []  # No specific position requirements
            }
            
            required_parts = position_requirements.get(submission_type, [])
            
            # Check if required body parts are involved
            if required_parts:
                missing_parts = [part for part in required_parts if part not in body_parts]
                if missing_parts:
                    return {
                        'valid': False,
                        'reason': f'Missing required body parts: {missing_parts}'
                    }
            
            # Additional position validation based on submission type
            if submission_type == 'armbar':
                # Check for hyperextension indicators
                if 'hyperextension' not in submission_event.additional_data:
                    return {
                        'valid': False,
                        'reason': 'Armbar requires hyperextension evidence'
                    }
            
            elif submission_type == 'triangle':
                # Check for proper triangle positioning
                if 'leg_around_neck' not in submission_event.additional_data:
                    return {
                        'valid': False,
                        'reason': 'Triangle requires leg around neck evidence'
                    }
            
            return {'valid': True, 'reason': 'Position validated'}
            
        except Exception as e:
            self.logger.error(f"Error validating position: {e}")
            return {
                'valid': False,
                'reason': f'Position validation error: {str(e)}'
            }
    
    def _validate_multiple_angles(self, submission_event) -> Dict[str, Any]:
        """Validate submission from multiple camera angles (if available)"""
        # Placeholder for multi-angle validation
        # In a full implementation, this would analyze the same submission
        # from different camera angles to increase confidence
        
        return {
            'valid': True,  # Assume valid for now
            'reason': 'Multi-angle validation not implemented'
        }
    
    def _determine_validation_result(self, reasons: List[ValidationReason], criteria: ValidationCriteria, submission_event) -> ValidationResult:
        """Determine the overall validation result"""
        
        # Check for immediate invalidity
        invalid_reasons = [
            ValidationReason.LOW_CONFIDENCE,
            ValidationReason.INSUFFICIENT_DURATION,
            ValidationReason.ILLEGAL_TECHNIQUE,
            ValidationReason.FALSE_POSITIVE,
            ValidationReason.DEFENSIVE_POSITION
        ]
        
        if any(reason in invalid_reasons for reason in reasons):
            return ValidationResult.INVALID
        
        # Check for conditions requiring confirmation
        confirmation_reasons = [
            ValidationReason.AMBIGUOUS_TAP,
            ValidationReason.DISPUTED_SUBMISSION,
            ValidationReason.UNCLEAR_TECHNIQUE,
            ValidationReason.REQUIRES_CONFIRMATION
        ]
        
        if any(reason in confirmation_reasons for reason in reasons):
            return ValidationResult.REQUIRES_CONFIRMATION
        
        # If no invalid reasons and no confirmation required, it's valid
        if not reasons:
            return ValidationResult.VALID
        
        # If only minor issues, might still be valid
        minor_issues = [
            ValidationReason.CLEAR_TAP_OUT,
            ValidationReason.REFEREE_STOPPAGE,
            ValidationReason.VERBAL_TAP,
            ValidationReason.TECHNICAL_SUBMISSION
        ]
        
        if all(reason in minor_issues for reason in reasons):
            return ValidationResult.VALID
        
        # Default to requiring confirmation for ambiguous cases
        return ValidationResult.REQUIRES_CONFIRMATION
    
    def _calculate_final_confidence(self, original_confidence: float, reasons: List[ValidationReason], criteria: ValidationCriteria) -> float:
        """Calculate final confidence score based on validation results"""
        confidence = original_confidence
        
        # Reduce confidence for problematic reasons
        confidence_penalties = {
            ValidationReason.LOW_CONFIDENCE: 0.2,
            ValidationReason.INSUFFICIENT_DURATION: 0.15,
            ValidationReason.ILLEGAL_TECHNIQUE: 0.5,
            ValidationReason.DEFENSIVE_POSITION: 0.3,
            ValidationReason.FALSE_POSITIVE: 0.4,
            ValidationReason.AMBIGUOUS_TAP: 0.2,
            ValidationReason.UNCLEAR_TECHNIQUE: 0.25
        }
        
        for reason in reasons:
            penalty = confidence_penalties.get(reason, 0.0)
            confidence *= (1.0 - penalty)
        
        # Boost confidence for positive indicators
        confidence_boosts = {
            ValidationReason.CLEAR_TAP_OUT: 0.1,
            ValidationReason.REFEREE_STOPPAGE: 0.2,
            ValidationReason.TECHNICAL_SUBMISSION: 0.15
        }
        
        for reason in reasons:
            boost = confidence_boosts.get(reason, 0.0)
            confidence = min(1.0, confidence * (1.0 + boost))
        
        return max(0.0, min(1.0, confidence))
    
    def confirm_submission(self, submission_id: str, confirmed: bool, referee_notes: str = "") -> bool:
        """Confirm or reject a pending submission"""
        try:
            if submission_id in self.pending_validations:
                validation = self.pending_validations[submission_id]
                
                if confirmed:
                    validation.result = ValidationResult.VALID
                    validation.referee_confirmed = True
                    validation.validator_notes += f" CONFIRMED by referee: {referee_notes}"
                    self.valid_submissions += 1
                else:
                    validation.result = ValidationResult.INVALID
                    validation.validator_notes += f" REJECTED by referee: {referee_notes}"
                    self.invalid_submissions += 1
                
                self.pending_submissions -= 1
                del self.pending_validations[submission_id]
                
                self.logger.info(f"Submission {submission_id} {'confirmed' if confirmed else 'rejected'}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Error confirming submission: {e}")
            return False
    
    def get_validation_stats(self) -> Dict[str, Any]:
        """Get validation statistics"""
        return {
            'total_validations': self.total_validations,
            'valid_submissions': self.valid_submissions,
            'invalid_submissions': self.invalid_submissions,
            'pending_submissions': self.pending_submissions,
            'validation_rate': (self.valid_submissions / self.total_validations * 100) if self.total_validations > 0 else 0,
            'pending_validations': list(self.pending_validations.keys())
        }
    
    def get_pending_validations(self) -> Dict[str, SubmissionValidation]:
        """Get all pending validations"""
        return self.pending_validations.copy()
    
    def get_validation_history(self, limit: int = 50) -> List[SubmissionValidation]:
        """Get recent validation history"""
        return list(self.validation_history)[-limit:]

# Global validator instance
submission_validator = SubmissionValidator()

def initialize_submission_validation() -> SubmissionValidator:
    """Initialize the submission validation system"""
    global submission_validator
    submission_validator = SubmissionValidator()
    return submission_validator