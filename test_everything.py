#!/usr/bin/env python3
"""
Comprehensive Testing Framework for BJJ AI Scorekeeping System
Tests ALL components to identify what's working and what's broken
"""

import sys
import cv2
import numpy as np
import mediapipe as mp
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import base64
import requests
from typing import Dict, List, Tuple, Optional
import traceback

class TestResults:
    def __init__(self):
        self.results = {}
        self.errors = []
        
    def add_test(self, name: str, passed: bool, details: str = ""):
        self.results[name] = {
            'passed': passed,
            'details': details,
            'timestamp': datetime.now().isoformat()
        }
        print(f"{'✅' if passed else '❌'} {name}: {details}")
        
    def add_error(self, test_name: str, error: Exception):
        error_info = {
            'test': test_name,
            'error': str(error),
            'traceback': traceback.format_exc()
        }
        self.errors.append(error_info)
        print(f"❌ {test_name}: ERROR - {str(error)}")
        
    def save_report(self):
        report_path = Path("test_report.json")
        with open(report_path, 'w') as f:
            json.dump({
                'results': self.results,
                'errors': self.errors,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
        print(f"\n📊 Test report saved to {report_path}")
        
    def print_summary(self):
        total = len(self.results)
        passed = sum(1 for r in self.results.values() if r['passed'])
        failed = total - passed
        
        print("\n" + "="*60)
        print("TEST SUMMARY")
        print("="*60)
        print(f"Total Tests: {total}")
        print(f"✅ Passed: {passed}")
        print(f"❌ Failed: {failed}")
        print(f"🔥 Errors: {len(self.errors)}")
        print("="*60)

class ComprehensiveTestFramework:
    def __init__(self):
        self.results = TestResults()
        self.test_image = None
        self.test_video_path = None
        
    def run_all_tests(self):
        """Run all tests in sequence"""
        print("="*60)
        print("BJJ AI SCOREKEEPING SYSTEM - COMPREHENSIVE TEST")
        print("="*60)
        print()
        
        # 1. Test MediaPipe Installation
        self.test_mediapipe_installation()
        
        # 2. Test Camera Access
        self.test_camera_access()
        
        # 3. Test Hand Detection
        self.test_hand_detection()
        
        # 4. Test Finger Counting
        self.test_finger_counting()
        
        # 5. Test Pose Detection
        self.test_pose_detection()
        
        # 6. Test YouTube Download
        self.test_youtube_download()
        
        # 7. Test Flask Server
        self.test_flask_server()
        
        # 8. Test Database
        self.test_database()
        
        # 9. Test File System
        self.test_file_system()
        
        # 10. Test Integration
        self.test_integration()
        
        # Save results
        self.results.save_report()
        self.results.print_summary()
        
    def test_mediapipe_installation(self):
        """Test if MediaPipe is properly installed and working"""
        try:
            import mediapipe as mp
            mp_hands = mp.solutions.hands
            mp_pose = mp.solutions.pose
            
            # Test Hands initialization
            hands = mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.3
            )
            
            # Test Pose initialization
            pose = mp_pose.Pose(
                static_image_mode=True,
                min_detection_confidence=0.3
            )
            
            self.results.add_test("MediaPipe Installation", True, f"Version: {mp.__version__}")
            
            # Test with dummy image
            dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
            dummy_image[:] = (255, 255, 255)  # White image
            
            hands_result = hands.process(dummy_image)
            pose_result = pose.process(dummy_image)
            
            self.results.add_test("MediaPipe Processing", True, "Can process images")
            
        except Exception as e:
            self.results.add_error("MediaPipe Installation", e)
            self.results.add_test("MediaPipe Installation", False, str(e))
            
    def test_camera_access(self):
        """Test if camera can be accessed"""
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    self.test_image = frame  # Save for later tests
                    h, w = frame.shape[:2]
                    self.results.add_test("Camera Access", True, f"Resolution: {w}x{h}")
                else:
                    self.results.add_test("Camera Access", False, "Cannot read frames")
            else:
                self.results.add_test("Camera Access", False, "Cannot open camera")
            cap.release()
        except Exception as e:
            self.results.add_error("Camera Access", e)
            self.results.add_test("Camera Access", False, str(e))
            
    def test_hand_detection(self):
        """Test hand detection on real or test image"""
        try:
            import mediapipe as mp
            mp_hands = mp.solutions.hands
            
            hands = mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.3,
                min_tracking_confidence=0.2
            )
            
            # Use captured image or create test image
            if self.test_image is None:
                # Create test image with hand-like shape
                self.test_image = np.ones((480, 640, 3), dtype=np.uint8) * 255
                cv2.circle(self.test_image, (320, 240), 50, (100, 100, 100), -1)
                
            rgb_image = cv2.cvtColor(self.test_image, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)
            
            if results.multi_hand_landmarks:
                num_hands = len(results.multi_hand_landmarks)
                self.results.add_test("Hand Detection", True, f"Detected {num_hands} hand(s)")
            else:
                self.results.add_test("Hand Detection", False, "No hands detected")
                
        except Exception as e:
            self.results.add_error("Hand Detection", e)
            self.results.add_test("Hand Detection", False, str(e))
            
    def test_finger_counting(self):
        """Test finger counting logic"""
        try:
            from pose_utils import FingerCounter
            
            counter = FingerCounter()
            
            # Test with image
            if self.test_image is not None:
                result = counter.count_fingers(self.test_image)
                
                if result['hand_detected']:
                    self.results.add_test("Finger Counting", True, 
                                        f"Fingers: {result['fingers']}, Confidence: {result['confidence']:.2f}")
                else:
                    self.results.add_test("Finger Counting", False, "No hand detected for counting")
            else:
                self.results.add_test("Finger Counting", False, "No test image available")
                
        except Exception as e:
            self.results.add_error("Finger Counting", e)
            self.results.add_test("Finger Counting", False, str(e))
            
    def test_pose_detection(self):
        """Test pose detection"""
        try:
            import mediapipe as mp
            mp_pose = mp.solutions.pose
            
            pose = mp_pose.Pose(
                static_image_mode=True,
                min_detection_confidence=0.3,
                min_tracking_confidence=0.2
            )
            
            if self.test_image is not None:
                rgb_image = cv2.cvtColor(self.test_image, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb_image)
                
                if results.pose_landmarks:
                    self.results.add_test("Pose Detection", True, "Pose landmarks detected")
                else:
                    self.results.add_test("Pose Detection", False, "No pose detected")
            else:
                self.results.add_test("Pose Detection", False, "No test image available")
                
        except Exception as e:
            self.results.add_error("Pose Detection", e)
            self.results.add_test("Pose Detection", False, str(e))
            
    def test_youtube_download(self):
        """Test YouTube video download"""
        try:
            # Check if yt-dlp is installed
            result = subprocess.run(['which', 'yt-dlp'], capture_output=True, text=True)
            
            if result.returncode != 0:
                self.results.add_test("YouTube Download", False, "yt-dlp not installed")
                return
                
            # Test with the provided video
            test_url = "https://www.youtube.com/watch?v=_m_ZyPQZflM"
            
            # Just check if we can get video info
            cmd = ['yt-dlp', '--dump-json', test_url]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                video_info = json.loads(result.stdout)
                title = video_info.get('title', 'Unknown')
                duration = video_info.get('duration', 0)
                self.results.add_test("YouTube Download", True, 
                                    f"Can access video: {title[:30]}... ({duration}s)")
            else:
                self.results.add_test("YouTube Download", False, "Cannot get video info")
                
        except subprocess.TimeoutExpired:
            self.results.add_test("YouTube Download", False, "Timeout accessing YouTube")
        except Exception as e:
            self.results.add_error("YouTube Download", e)
            self.results.add_test("YouTube Download", False, str(e))
            
    def test_flask_server(self):
        """Test if Flask server is running"""
        try:
            # Try both ports
            for port in [5000, 5001]:
                try:
                    response = requests.get(f'http://localhost:{port}/', timeout=2)
                    if response.status_code == 200:
                        self.results.add_test("Flask Server", True, f"Running on port {port}")
                        return
                except:
                    continue
                    
            self.results.add_test("Flask Server", False, "Not running on ports 5000 or 5001")
            
        except Exception as e:
            self.results.add_error("Flask Server", e)
            self.results.add_test("Flask Server", False, str(e))
            
    def test_database(self):
        """Test database connectivity"""
        try:
            import psycopg2
            from database_manager import DatabaseManager
            
            db = DatabaseManager()
            
            # Test connection
            with db.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT version()")
                    version = cursor.fetchone()[0]
                    self.results.add_test("Database", True, f"PostgreSQL: {version[:30]}...")
                    
        except Exception as e:
            self.results.add_error("Database", e)
            self.results.add_test("Database", False, str(e))
            
    def test_file_system(self):
        """Test file system structure"""
        try:
            required_dirs = [
                'training_data',
                'youtube_videos',
                'debug_frames',
                'templates',
                'static'
            ]
            
            missing = []
            for dir_name in required_dirs:
                dir_path = Path(dir_name)
                if not dir_path.exists():
                    missing.append(dir_name)
                    dir_path.mkdir(parents=True, exist_ok=True)
                    
            if missing:
                self.results.add_test("File System", True, 
                                    f"Created missing dirs: {', '.join(missing)}")
            else:
                self.results.add_test("File System", True, "All required directories exist")
                
        except Exception as e:
            self.results.add_error("File System", e)
            self.results.add_test("File System", False, str(e))
            
    def test_integration(self):
        """Test end-to-end integration"""
        try:
            # Check if server is running
            port = None
            for p in [5000, 5001]:
                try:
                    response = requests.get(f'http://localhost:{p}/', timeout=2)
                    if response.status_code == 200:
                        port = p
                        break
                except:
                    continue
                    
            if not port:
                self.results.add_test("Integration", False, "Server not running")
                return
                
            # Test analyze_frame_simple endpoint
            if self.test_image is not None:
                # Convert image to base64
                _, buffer = cv2.imencode('.jpg', self.test_image)
                image_base64 = base64.b64encode(buffer).decode('utf-8')
                
                response = requests.post(
                    f'http://localhost:{port}/analyze_frame_simple',
                    json={'frame': image_base64},
                    timeout=5
                )
                
                if response.status_code == 200:
                    data = response.json()
                    self.results.add_test("Integration", True, 
                                        f"API working - Detected: {data.get('hand_detected', False)}")
                else:
                    self.results.add_test("Integration", False, 
                                        f"API error: {response.status_code}")
            else:
                self.results.add_test("Integration", False, "No test image for integration test")
                
        except Exception as e:
            self.results.add_error("Integration", e)
            self.results.add_test("Integration", False, str(e))

def main():
    """Run comprehensive tests"""
    tester = ComprehensiveTestFramework()
    tester.run_all_tests()
    
    # Provide recommendations
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    with open('test_report.json', 'r') as f:
        report = json.load(f)
        
    failed_tests = [name for name, result in report['results'].items() if not result['passed']]
    
    if not failed_tests:
        print("✅ All systems operational!")
    else:
        print("Fix these issues:")
        for test in failed_tests:
            print(f"  • {test}")
            
    if report['errors']:
        print("\n⚠️  Critical errors found - check test_report.json for details")

if __name__ == "__main__":
    main()