"""
Simple System Diagnostics
Quick status checks without complex dependencies
"""

import os
import psutil
import time
from datetime import datetime

def get_simple_diagnostics():
    """Get simple system diagnostics without complex dependencies"""
    
    diagnostics = {
        'timestamp': datetime.now().isoformat(),
        'system': {},
        'services': {},
        'detection': {},
        'database': {}
    }
    
    # System metrics
    try:
        diagnostics['system'] = {
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_usage': psutil.disk_usage('/').percent,
            'python_version': os.sys.version.split()[0]
        }
    except:
        diagnostics['system'] = {'status': 'error'}
    
    # MediaPipe status
    try:
        import mediapipe as mp
        diagnostics['services']['mediapipe'] = {
            'status': 'online',
            'version': mp.__version__
        }
    except:
        diagnostics['services']['mediapipe'] = {'status': 'offline'}
    
    # Detection system
    try:
        from pose_utils import finger_counter
        if finger_counter:
            diagnostics['detection'] = {
                'status': 'online',
                'hand_detection': 'ready',
                'pose_detection': 'ready'
            }
        else:
            diagnostics['detection'] = {'status': 'not initialized'}
    except:
        diagnostics['detection'] = {'status': 'error'}
    
    # Database
    try:
        from database_sqlite import db
        if db.test_connection():
            diagnostics['database'] = {
                'status': 'online',
                'type': 'SQLite',
                'path': db.db_path
            }
        else:
            diagnostics['database'] = {'status': 'offline'}
    except:
        diagnostics['database'] = {'status': 'not configured'}
    
    return diagnostics