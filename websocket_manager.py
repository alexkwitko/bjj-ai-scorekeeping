
from flask_socketio import SocketIO, emit
import json
import time

socketio = SocketIO(cors_allowed_origins="*")

class WebSocketManager:
    def __init__(self, app):
        self.socketio = SocketIO(app, cors_allowed_origins="*")
        self.setup_events()
        
    def setup_events(self):
        @self.socketio.on('connect')
        def handle_connect():
            print('Client connected')
            emit('connected', {'data': 'Connected to server'})
        
        @self.socketio.on('disconnect')
        def handle_disconnect():
            print('Client disconnected')
        
        @self.socketio.on('frame_data')
        def handle_frame(data):
            # Process frame and emit results
            result = process_frame(data['frame'])
            emit('detection_result', result, broadcast=True)
        
        @self.socketio.on('score_update')
        def handle_score(data):
            # Broadcast score to all clients
            emit('score_changed', data, broadcast=True)
    
    def emit_detection(self, detection_data):
        """Emit detection to all connected clients"""
        self.socketio.emit('detection_update', detection_data)
    
    def emit_score(self, score_data):
        """Emit score update"""
        self.socketio.emit('score_update', score_data)
    
    def send_database_status(self, status_data):
        """Send database status update"""
        self.socketio.emit('database_status', status_data)

def init_websockets(app):
    """Initialize WebSocket manager for the Flask app"""
    try:
        ws_manager = WebSocketManager(app)
        return ws_manager  # Return the manager, not just socketio
    except Exception as e:
        print(f"Warning: WebSocket initialization failed: {e}")
        # Return a mock manager for compatibility
        return MockWebSocketManager(app)

class MockWebSocketManager:
    """Mock WebSocket manager for fallback"""
    def __init__(self, app):
        from flask_socketio import SocketIO
        self.socketio = SocketIO(app, cors_allowed_origins="*")
    
    def emit_detection(self, data):
        pass
    
    def emit_score(self, data):
        pass
    
    def send_database_status(self, data):
        pass

def process_frame(frame_data):
    """Process frame data with real detection"""
    from pose_utils import count_fingers
    import base64
    import numpy as np
    import cv2
    
    try:
        # Decode base64 frame
        image_data = base64.b64decode(frame_data.split(',')[1] if ',' in frame_data else frame_data)
        nparr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Real detection
        result = count_fingers(frame)
        
        return {
            'status': 'processed',
            'timestamp': time.time(),
            'detection': result
        }
    except Exception as e:
        return {
            'status': 'error',
            'timestamp': time.time(),
            'error': str(e)
        }
