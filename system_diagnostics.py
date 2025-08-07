"""
System Diagnostics and Health Monitoring
Provides real-time status of all BJJ scoring system components
"""

import os
import sys
import cv2
import numpy as np
import psutil
import platform
from datetime import datetime
import traceback

def get_system_info():
    """Get basic system information"""
    try:
        return {
            'platform': platform.platform(),
            'python_version': sys.version,
            'opencv_version': cv2.__version__,
            'numpy_version': np.__version__,
            'cpu_count': psutil.cpu_count(),
            'memory_total': f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
            'memory_available': f"{psutil.virtual_memory().available / (1024**3):.1f} GB",
            'memory_percent': f"{psutil.virtual_memory().percent:.1f}%",
            'disk_usage': f"{psutil.disk_usage('/').percent:.1f}%"
        }
    except Exception as e:
        return {'error': f"Failed to get system info: {str(e)}"}

def test_camera():
    """Test camera availability and functionality"""
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return {
                'status': 'error',
                'message': 'Camera not accessible - check permissions',
                'details': 'On macOS, grant camera permissions in System Preferences > Security & Privacy > Camera'
            }
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return {
                'status': 'error',
                'message': 'Camera opened but cannot read frames',
                'details': 'Camera may be in use by another application'
            }
        
        return {
            'status': 'success',
            'message': 'Camera working properly',
            'details': f'Frame size: {frame.shape[1]}x{frame.shape[0]}'
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'message': f'Camera test failed: {str(e)}',
            'details': traceback.format_exc()
        }

def test_mediapipe():
    """Test MediaPipe functionality"""
    try:
        import mediapipe as mp
        
        # Test hands
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.1,
            min_tracking_confidence=0.1
        )
        
        # Test pose
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.1
        )
        
        # Test with dummy image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
        
        hands_result = hands.process(rgb_image)
        pose_result = pose.process(rgb_image)
        
        hands.close()
        pose.close()
        
        return {
            'status': 'success',
            'message': 'MediaPipe initialized successfully',
            'details': {
                'hands_available': True,
                'pose_available': True,
                'hands_result': 'No hands detected (expected for blank image)',
                'pose_result': 'No pose detected (expected for blank image)'
            }
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'message': f'MediaPipe test failed: {str(e)}',
            'details': traceback.format_exc()
        }

def test_pose_utils():
    """Test our pose_utils module"""
    try:
        from pose_utils import analyze_frame, finger_counter
        
        if finger_counter is None:
            return {
                'status': 'error',
                'message': 'FingerCounter not initialized',
                'details': 'Check pose_utils.py initialization'
            }
        
        # Test with dummy image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = analyze_frame(test_image)
        
        return {
            'status': 'success',
            'message': 'pose_utils working correctly',
            'details': {
                'finger_counter_initialized': finger_counter is not None,
                'analyze_frame_result': result,
                'expected_result': 'Empty arrays for blank image'
            }
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'message': f'pose_utils test failed: {str(e)}',
            'details': traceback.format_exc()
        }

def test_file_system():
    """Test file system and required directories"""
    try:
        required_dirs = ['videos', 'frames', 'models', 'static', 'templates']
        results = {}
        
        for dir_name in required_dirs:
            if os.path.exists(dir_name):
                file_count = len([f for f in os.listdir(dir_name) if os.path.isfile(os.path.join(dir_name, f))])
                results[dir_name] = {
                    'exists': True,
                    'writable': os.access(dir_name, os.W_OK),
                    'file_count': file_count
                }
            else:
                results[dir_name] = {
                    'exists': False,
                    'writable': False,
                    'file_count': 0
                }
        
        return {
            'status': 'success',
            'message': 'File system check completed',
            'details': results
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'message': f'File system test failed: {str(e)}',
            'details': traceback.format_exc()
        }

def test_dependencies():
    """Test all required Python dependencies"""
    required_packages = [
        'flask', 'opencv-python', 'mediapipe', 'numpy', 'pillow',
        'werkzeug', 'scikit-learn', 'matplotlib', 'seaborn', 'psutil'
    ]
    
    results = {}
    
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
                results[package] = {'installed': True, 'version': cv2.__version__}
            elif package == 'pillow':
                import PIL
                results[package] = {'installed': True, 'version': PIL.__version__}
            else:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
                results[package] = {'installed': True, 'version': version}
        except ImportError:
            results[package] = {'installed': False, 'version': None}
        except Exception as e:
            results[package] = {'installed': False, 'error': str(e)}
    
    return {
        'status': 'success',
        'message': 'Dependency check completed',
        'details': results
    }

def run_full_diagnostics():
    """Run all diagnostic tests"""
    diagnostics = {
        'timestamp': datetime.now().isoformat(),
        'system_info': get_system_info(),
        'camera_test': test_camera(),
        'mediapipe_test': test_mediapipe(),
        'pose_utils_test': test_pose_utils(),
        'file_system_test': test_file_system(),
        'dependencies_test': test_dependencies()
    }
    
    # Calculate overall health
    error_count = 0
    total_tests = 0
    
    for test_name, result in diagnostics.items():
        if test_name == 'timestamp' or test_name == 'system_info':
            continue
        total_tests += 1
        if isinstance(result, dict) and result.get('status') == 'error':
            error_count += 1
    
    health_percentage = ((total_tests - error_count) / total_tests * 100) if total_tests > 0 else 0
    
    diagnostics['overall_health'] = {
        'percentage': round(health_percentage, 1),
        'status': 'healthy' if health_percentage >= 80 else 'warning' if health_percentage >= 60 else 'critical',
        'errors': error_count,
        'total_tests': total_tests
    }
    
    return diagnostics

if __name__ == "__main__":
    # Test diagnostics
    print("🔍 Running System Diagnostics...")
    results = run_full_diagnostics()
    
    print(f"\n📊 Overall Health: {results['overall_health']['percentage']}%")
    print(f"Status: {results['overall_health']['status'].upper()}")
    print(f"Errors: {results['overall_health']['errors']}/{results['overall_health']['total_tests']}")
    
    for test_name, result in results.items():
        if test_name in ['timestamp', 'overall_health', 'system_info']:
            continue
        print(f"\n{test_name}: {result.get('status', 'unknown')}")
        print(f"  {result.get('message', 'No message')}")
