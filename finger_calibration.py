#!/usr/bin/env python3

import cv2
import json
import numpy as np
from datetime import datetime
from pose_utils import FingerCounter
import os

class FingerCalibrationSystem:
    def __init__(self):
        self.finger_counter = FingerCounter()
        self.calibration_data = {
            'created': datetime.now().isoformat(),
            'samples': {},
            'distance_profiles': {
                'close': {},
                'far': {}
            },
            'hand_profiles': {
                'bracelet_hand': {},
                'watch_hand': {}
            }
        }
        self.calibration_file = 'finger_calibration_data.json'
        
        # Load existing calibration if exists
        self.load_existing_calibration()
    
    def load_existing_calibration(self):
        """Load existing calibration data"""
        try:
            if os.path.exists(self.calibration_file):
                with open(self.calibration_file, 'r') as f:
                    self.calibration_data = json.load(f)
                print("✅ Loaded existing calibration data")
        except Exception as e:
            print(f"⚠️ Could not load existing calibration: {e}")
    
    def save_calibration(self):
        """Save calibration data"""
        try:
            with open(self.calibration_file, 'w') as f:
                json.dump(self.calibration_data, f, indent=2)
            print("✅ Calibration data saved")
        except Exception as e:
            print(f"❌ Could not save calibration: {e}")
    
    def run_calibration(self):
        """Run the full calibration process"""
        print("=== FINGER CALIBRATION SYSTEM ===")
        print("This will calibrate finger detection for YOUR hands")
        print("We'll test different positions, distances, and hand types")
        print()
        
        # Define calibration sequence
        calibration_sequence = [
            # Close distance - Bracelet Hand
            ('close', 'bracelet_hand', 'fist', "Make a TIGHT FIST with your BRACELET HAND (close to camera)"),
            ('close', 'bracelet_hand', '1', "Show 1 FINGER with your BRACELET HAND (close to camera)"),
            ('close', 'bracelet_hand', '2', "Show 2 FINGERS with your BRACELET HAND (close to camera)"),
            ('close', 'bracelet_hand', '3', "Show 3 FINGERS with your BRACELET HAND (close to camera)"),
            ('close', 'bracelet_hand', '4', "Show 4 FINGERS with your BRACELET HAND (close to camera)"),
            ('close', 'bracelet_hand', '5', "Show 5 FINGERS (open hand) with your BRACELET HAND (close to camera)"),
            
            # Far distance - Bracelet Hand  
            ('far', 'bracelet_hand', 'fist', "Make a TIGHT FIST with your BRACELET HAND (step back, far from camera)"),
            ('far', 'bracelet_hand', '1', "Show 1 FINGER with your BRACELET HAND (far from camera)"),
            ('far', 'bracelet_hand', '2', "Show 2 FINGERS with your BRACELET HAND (far from camera)"),
            ('far', 'bracelet_hand', '3', "Show 3 FINGERS with your BRACELET HAND (far from camera)"),
            ('far', 'bracelet_hand', '4', "Show 4 FINGERS with your BRACELET HAND (far from camera)"),
            ('far', 'bracelet_hand', '5', "Show 5 FINGERS (open hand) with your BRACELET HAND (far from camera)"),
            
            # Close distance - Watch Hand
            ('close', 'watch_hand', 'fist', "Make a TIGHT FIST with your WATCH HAND (close to camera)"),
            ('close', 'watch_hand', '1', "Show 1 FINGER with your WATCH HAND (close to camera)"),
            ('close', 'watch_hand', '2', "Show 2 FINGERS with your WATCH HAND (close to camera)"),
            ('close', 'watch_hand', '3', "Show 3 FINGERS with your WATCH HAND (close to camera)"),
            ('close', 'watch_hand', '4', "Show 4 FINGERS with your WATCH HAND (close to camera)"),
            ('close', 'watch_hand', '5', "Show 5 FINGERS (open hand) with your WATCH HAND (close to camera)"),
            
            # Far distance - Watch Hand
            ('far', 'watch_hand', 'fist', "Make a TIGHT FIST with your WATCH HAND (step back, far from camera)"),
            ('far', 'watch_hand', '1', "Show 1 FINGER with your WATCH HAND (far from camera)"),
            ('far', 'watch_hand', '2', "Show 2 FINGERS with your WATCH HAND (far from camera)"),
            ('far', 'watch_hand', '3', "Show 3 FINGERS with your WATCH HAND (far from camera)"),
            ('far', 'watch_hand', '4', "Show 4 FINGERS with your WATCH HAND (far from camera)"),
            ('far', 'watch_hand', '5', "Show 5 FINGERS (open hand) with your WATCH HAND (far from camera)"),
        ]
        
        cap = cv2.VideoCapture(0)
        current_step = 0
        
        print("AUTO-CAPTURE MODE: 5 second countdown for each position")
        print("Press Q to quit, SPACE to skip to next step")
        print("=" * 60)
        
        while current_step < len(calibration_sequence):
            ret, frame = cap.read()
            if not ret:
                continue
                
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            distance, hand_type, finger_count, instruction = calibration_sequence[current_step]
            
            # Auto-capture countdown
            if not hasattr(self, 'step_start_time'):
                self.step_start_time = cv2.getTickCount()
                print(f"\n👉 {instruction}")
                print("⏱️  Get ready... 5 second countdown starting!")
            
            elapsed = (cv2.getTickCount() - self.step_start_time) / cv2.getTickFrequency()
            countdown = max(0, 5 - int(elapsed))
            
            # Show instruction on frame
            cv2.putText(frame, f"Step {current_step + 1}/{len(calibration_sequence)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"{distance.upper()} - {hand_type.replace('_', ' ').upper()}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(frame, f"Target: {finger_count.upper()}", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Countdown display
            if countdown > 0:
                cv2.putText(frame, f"COUNTDOWN: {countdown}", 
                           (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
                cv2.putText(frame, "Get into position!", 
                           (10, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                cv2.putText(frame, "CAPTURING NOW!", 
                           (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            
            # Split instruction into lines if too long
            words = instruction.split()
            line1 = ' '.join(words[:8])
            line2 = ' '.join(words[8:]) if len(words) > 8 else ""
            
            cv2.putText(frame, line1, (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if line2:
                cv2.putText(frame, line2, (10, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.putText(frame, "Press SPACE to skip, Q to quit", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow('Finger Calibration', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' ') or elapsed >= 5:  # Auto-capture after 5 seconds OR manual skip
                # Capture and analyze this position
                print(f"\n📸 Capturing: {instruction}")
                
                # Analyze current frame
                analysis = self.finger_counter.analyze_frame(frame)
                
                # Store calibration data
                sample_key = f"{distance}_{hand_type}_{finger_count}"
                
                if sample_key not in self.calibration_data['samples']:
                    self.calibration_data['samples'][sample_key] = []
                
                sample_data = {
                    'timestamp': datetime.now().isoformat(),
                    'expected_fingers': finger_count if finger_count != 'fist' else '0',
                    'detected_fingers': analysis['finger_counts'],
                    'max_detected': max(analysis['finger_counts']) if analysis['finger_counts'] else 0,
                    'referee_arm': analysis['referee_arm'],
                    'arm_confidence': analysis['arm_confidence'],
                    'distance': distance,
                    'hand_type': hand_type
                }
                
                self.calibration_data['samples'][sample_key].append(sample_data)
                
                print(f"   Expected: {finger_count}")
                print(f"   Detected: {analysis['finger_counts']} (max: {max(analysis['finger_counts']) if analysis['finger_counts'] else 0})")
                print(f"   Referee arm: {analysis['referee_arm']} (confidence: {analysis['arm_confidence']:.3f})")
                print(f"   ✅ Sample saved")
                
                current_step += 1
                delattr(self, 'step_start_time')  # Reset timer for next step
                
                if current_step < len(calibration_sequence):
                    print(f"\n👉 Next: {calibration_sequence[current_step][3]}")
                else:
                    print("\n🎉 Calibration complete!")
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Analyze and save calibration
        self.analyze_calibration()
        self.save_calibration()
        self.print_calibration_summary()
    
    def analyze_calibration(self):
        """Analyze calibration data and create profiles"""
        print("\n📊 Analyzing calibration data...")
        
        # Create distance and hand profiles
        for sample_key, samples in self.calibration_data['samples'].items():
            distance, hand_type, expected_fingers = sample_key.split('_', 2)
            
            # Average the samples for this configuration
            if samples:
                avg_detected = sum(s['max_detected'] for s in samples) / len(samples)
                avg_confidence = sum(s['arm_confidence'] for s in samples) / len(samples)
                
                # Store in distance profile
                if distance not in self.calibration_data['distance_profiles']:
                    self.calibration_data['distance_profiles'][distance] = {}
                
                self.calibration_data['distance_profiles'][distance][expected_fingers] = {
                    'avg_detected': avg_detected,
                    'samples_count': len(samples),
                    'raw_detections': [s['max_detected'] for s in samples]
                }
                
                # Store in hand profile
                if hand_type not in self.calibration_data['hand_profiles']:
                    self.calibration_data['hand_profiles'][hand_type] = {}
                
                self.calibration_data['hand_profiles'][hand_type][expected_fingers] = {
                    'avg_detected': avg_detected,
                    'avg_confidence': avg_confidence,
                    'samples_count': len(samples)
                }
    
    def print_calibration_summary(self):
        """Print calibration summary"""
        print("\n" + "=" * 60)
        print("📋 CALIBRATION SUMMARY")
        print("=" * 60)
        
        # Distance analysis
        print("\n🏃 DISTANCE ANALYSIS:")
        for distance in ['close', 'far']:
            if distance in self.calibration_data['distance_profiles']:
                print(f"\n{distance.upper()} Distance:")
                profile = self.calibration_data['distance_profiles'][distance]
                for expected, data in profile.items():
                    accuracy = (data['avg_detected'] / (int(expected) if expected.isdigit() else 0)) * 100 if expected.isdigit() and int(expected) > 0 else 0
                    print(f"  {expected} fingers: detected {data['avg_detected']:.1f} avg ({accuracy:.1f}% accurate)")
        
        # Hand type analysis  
        print("\n👋 HAND TYPE ANALYSIS:")
        for hand_type in ['bracelet_hand', 'watch_hand']:
            if hand_type in self.calibration_data['hand_profiles']:
                print(f"\n{hand_type.replace('_', ' ').title()}:")
                profile = self.calibration_data['hand_profiles'][hand_type]
                for expected, data in profile.items():
                    accuracy = (data['avg_detected'] / (int(expected) if expected.isdigit() else 0)) * 100 if expected.isdigit() and int(expected) > 0 else 0
                    print(f"  {expected} fingers: detected {data['avg_detected']:.1f} avg, arm confidence {data['avg_confidence']:.3f} ({accuracy:.1f}% accurate)")
        
        print(f"\n💾 Calibration data saved to: {self.calibration_file}")
        print("This data will be used to improve finger detection accuracy!")

if __name__ == '__main__':
    calibration_system = FingerCalibrationSystem()
    calibration_system.run_calibration()