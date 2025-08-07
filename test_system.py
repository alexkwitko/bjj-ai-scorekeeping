#!/usr/bin/env python3
"""
Test script for BJJ Gesture AI System
Run this to verify all components are working correctly
"""

import os
import sys
import json
import tempfile
import numpy as np
import cv2

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import flask
        print("✓ Flask imported successfully")
    except ImportError as e:
        print(f"✗ Flask import failed: {e}")
        return False
    
    try:
        import tensorflow as tf
        print("✓ TensorFlow imported successfully")
    except ImportError as e:
        print(f"✗ TensorFlow import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print("✓ MediaPipe imported successfully")
    except ImportError as e:
        print(f"✗ MediaPipe import failed: {e}")
        return False
    
    try:
        import cv2
        print("✓ OpenCV imported successfully")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    return True

def test_directories():
    """Test if required directories can be created"""
    print("\nTesting directory creation...")
    
    directories = [
        'gesture_data',
        'gesture_data/videos',
        'gesture_data/frames',
        'gesture_data/model',
        'scoring',
        'templates',
        'static/css'
    ]
    
    for directory in directories:
        try:
            os.makedirs(directory, exist_ok=True)
            print(f"✓ Directory '{directory}' created/verified")
        except Exception as e:
            print(f"✗ Failed to create directory '{directory}': {e}")
            return False
    
    return True

def test_scoring_system():
    """Test the scoring system"""
    print("\nTesting scoring system...")
    
    try:
        from scoring import reset_match, get_score_json, update_score
        
        # Reset match
        reset_match()
        print("✓ Match reset successfully")
        
        # Get initial score
        score = get_score_json()
        if score['blue']['points'] == 0 and score['red']['points'] == 0:
            print("✓ Initial score is correct")
        else:
            print("✗ Initial score is incorrect")
            return False
        
        # Test score update
        update_score('blue', 'sweep')
        score = get_score_json()
        if score['blue']['points'] == 2:
            print("✓ Score update working correctly")
        else:
            print("✗ Score update failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Scoring system test failed: {e}")
        return False

def test_gesture_model():
    """Test gesture model creation"""
    print("\nTesting gesture model...")
    
    try:
        from gesture_model import create_model
        
        # Create a simple model
        model = create_model(num_classes=8, input_shape=(64, 64, 3))
        print("✓ Model created successfully")
        
        # Test model prediction shape
        test_input = np.random.random((1, 64, 64, 3))
        prediction = model.predict(test_input, verbose=0)
        
        if prediction.shape == (1, 8):
            print("✓ Model prediction shape is correct")
        else:
            print(f"✗ Model prediction shape is incorrect: {prediction.shape}")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Gesture model test failed: {e}")
        return False

def test_utils():
    """Test utility functions"""
    print("\nTesting utility functions...")
    
    try:
        from utils import crop_hand_region
        
        # Create a test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test hand cropping
        cropped = crop_hand_region(test_image)
        
        if cropped.shape == (128, 128, 3):
            print("✓ Hand cropping function working")
        else:
            print(f"✗ Hand cropping failed: {cropped.shape}")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Utils test failed: {e}")
        return False

def test_winner_detection():
    """Test winner detection system"""
    print("\nTesting winner detection...")
    
    try:
        from winner_detection import WinnerDetector
        
        # Create detector
        detector = WinnerDetector()
        print("✓ Winner detector created successfully")
        
        # Test with dummy image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test arm raise detection
        arm_side, confidence = detector.detect_arm_raise(test_image)
        print(f"✓ Arm raise detection working (result: {arm_side}, confidence: {confidence})")
        
        # Test belt color detection
        belt_colors = detector.detect_belt_colors(test_image)
        print(f"✓ Belt color detection working (result: {belt_colors})")
        
        return True
        
    except Exception as e:
        print(f"✗ Winner detection test failed: {e}")
        return False

def test_flask_app():
    """Test Flask app creation"""
    print("\nTesting Flask app...")
    
    try:
        from app import app
        
        # Test app creation
        if app is not None:
            print("✓ Flask app created successfully")
        else:
            print("✗ Flask app creation failed")
            return False
        
        # Test routes
        with app.test_client() as client:
            # Test home page
            response = client.get('/')
            if response.status_code == 200:
                print("✓ Home page route working")
            else:
                print(f"✗ Home page route failed: {response.status_code}")
                return False
            
            # Test admin page
            response = client.get('/admin')
            if response.status_code == 200:
                print("✓ Admin page route working")
            else:
                print(f"✗ Admin page route failed: {response.status_code}")
                return False
            
            # Test test page
            response = client.get('/test')
            if response.status_code == 200:
                print("✓ Test page route working")
            else:
                print(f"✗ Test page route failed: {response.status_code}")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ Flask app test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("BJJ Gesture AI System - Component Tests")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_directories,
        test_scoring_system,
        test_gesture_model,
        test_utils,
        test_winner_detection,
        test_flask_app
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                print(f"✗ Test '{test.__name__}' failed")
        except Exception as e:
            print(f"✗ Test '{test.__name__}' crashed: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nTo start the application:")
        print("1. python app.py")
        print("2. Open http://localhost:5000 in your browser")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 