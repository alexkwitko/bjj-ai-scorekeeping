import json
import os
import time
import threading
from datetime import datetime, timedelta

SCORE_FILE = 'scoring/score_state.json'
MATCH_LOG_FILE = 'scoring/match_log.json'

# Ensure scoring directory exists
os.makedirs('scoring', exist_ok=True)

class MatchTimer:
    """Thread-safe timer for BJJ matches"""
    def __init__(self):
        self.start_time = None
        self.pause_time = None
        self.total_paused_time = timedelta(0)
        self.is_running = False
        self.is_paused = False
        self.lock = threading.Lock()
    
    def start(self):
        """Start the timer"""
        with self.lock:
            if not self.is_running:
                self.start_time = datetime.now()
                self.is_running = True
                self.is_paused = False
                self.total_paused_time = timedelta(0)
    
    def pause(self):
        """Pause the timer"""
        with self.lock:
            if self.is_running and not self.is_paused:
                self.pause_time = datetime.now()
                self.is_paused = True
    
    def resume(self):
        """Resume the timer"""
        with self.lock:
            if self.is_running and self.is_paused:
                self.total_paused_time += datetime.now() - self.pause_time
                self.is_paused = False
    
    def stop(self):
        """Stop the timer"""
        with self.lock:
            self.is_running = False
            self.is_paused = False
    
    def get_elapsed_time(self):
        """Get elapsed time as string MM:SS"""
        with self.lock:
            if not self.is_running:
                return "00:00"
            
            if self.is_paused:
                elapsed = self.pause_time - self.start_time - self.total_paused_time
            else:
                elapsed = datetime.now() - self.start_time - self.total_paused_time
            
            total_seconds = int(elapsed.total_seconds())
            minutes = total_seconds // 60
            seconds = total_seconds % 60
            return f"{minutes:02d}:{seconds:02d}"

# Global timer instance
match_timer = MatchTimer()

def get_score_json():
    """Get current score state from JSON file"""
    if not os.path.exists(SCORE_FILE):
        reset_match()
    
    with open(SCORE_FILE, 'r') as f:
        score_data = json.load(f)
    
    # Update timer
    score_data['timer'] = match_timer.get_elapsed_time()
    
    return score_data

def award_points_by_fingers(finger_count, referee_arm):
    """Award points based on finger count and referee arm position"""
    if referee_arm == "left":
        player = "dual_belt_fighter"  # Fighter with yellow-green stripe belt
    else:
        player = "single_belt_fighter"  # Fighter with single belt
    
    # Award points based on finger count
    if finger_count == 2:
        points = 2
    elif finger_count == 3:
        points = 3
    elif finger_count == 4:
        points = 4
    elif finger_count == 1:
        points = "advantage"
    else:
        return None  # do nothing for other finger counts

    # Update score and log the award
    success = update_score(player, points)
    if success:
        log_points_award(player, points, finger_count, referee_arm)
        return {
            'fighter': player,
            'points': points,
            'finger_count': finger_count,
            'referee_arm': referee_arm
        }
    return None

def log_points_award(fighter, points, finger_count, referee_arm):
    """Log points awarded to a fighter"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    
    # Get current score
    score_data = get_score_json()
    current_score = score_data[fighter]['points']
    
    # Create log entry
    log_entry = {
        'timestamp': timestamp,
        'fighter': fighter,
        'points': points,
        'finger_count': finger_count,
        'referee_arm': referee_arm,
        'total_score': current_score
    }
    
    # Add to points log
    if 'points_log' not in score_data:
        score_data['points_log'] = []
    
    score_data['points_log'].append(log_entry)
    
    # Keep only last 50 entries to prevent memory issues
    if len(score_data['points_log']) > 50:
        score_data['points_log'] = score_data['points_log'][-50:]
    
    # Save updated score with log
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)
    
    print(f"🎯 POINTS AWARDED: {fighter} +{points} ({finger_count} fingers, {referee_arm} arm) at {timestamp}")

def get_points_log():
    """Get the points award log"""
    score_data = get_score_json()
    return score_data.get('points_log', [])

def clear_points_log():
    """Clear the points award log"""
    score_data = get_score_json()
    score_data['points_log'] = []
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)

def update_score(player, points):
    """Update score based on finger count"""
    score_data = get_score_json()
    
    # Score mapping
    score_mapping = {
        'advantage': {'points': 0, 'advantages': 1, 'penalties': 0},
        'penalty': {'points': 0, 'advantages': 0, 'penalties': 1}
    }
    
    # Handle direct point values or gesture names
    if isinstance(points, int):
        # Direct point value
        score_data[player]['points'] += points
        gesture_name = f"{points}_points"
    elif points in score_mapping:
        # Gesture name
        mapping = score_mapping[points]
        score_data[player]['points'] += mapping['points']
        score_data[player]['advantages'] += mapping['advantages']
        score_data[player]['penalties'] += mapping['penalties']
        gesture_name = points
    else:
        # Unknown gesture
        return False
    
    # Log the gesture
    log_gesture(player, gesture_name, score_data[player])
    
    # Save updated score
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)
    
    return True

def reset_match():
    """Reset match state and timer"""
    empty_score = {
        "single_belt_fighter": {
            "points": 0,
            "advantages": 0,
            "penalties": 0
        },
        "dual_belt_fighter": {
            "points": 0,
            "advantages": 0,
            "penalties": 0
        },
        "state": "idle",
        "timer": "00:00",
        "gesture_history": [],
        "match_start_time": None,
        "match_end_time": None,
        "winner": None
    }
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(empty_score, f, indent=2)
    
    # Reset timer
    match_timer.stop()
    
    return empty_score

def start_match():
    """Start the match timer"""
    score_data = get_score_json()
    score_data['state'] = 'combate'
    score_data['match_start_time'] = datetime.now().isoformat()
    score_data['gesture_history'] = []
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)
    
    match_timer.start()

def pause_match():
    """Pause the match timer"""
    score_data = get_score_json()
    score_data['state'] = 'pause'
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)
    
    match_timer.pause()

def resume_match():
    """Resume the match timer"""
    score_data = get_score_json()
    score_data['state'] = 'combate'
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)
    
    match_timer.resume()

def end_match():
    """End the match and determine winner"""
    score_data = get_score_json()
    score_data['state'] = 'stop'
    score_data['match_end_time'] = datetime.now().isoformat()
    
    # Determine winner based on points
    fighters = ['single_belt_fighter', 'dual_belt_fighter']
    max_points = -1
    winner = None
    
    for fighter in fighters:
        fighter_score = score_data[fighter]['points']
        if fighter_score > max_points:
            max_points = fighter_score
            winner = fighter
    
    # If tie, check advantages
    if max_points > 0:
        tied_fighters = [f for f in fighters if score_data[f]['points'] == max_points]
        if len(tied_fighters) > 1:
            max_advantages = -1
            for fighter in tied_fighters:
                fighter_advantages = score_data[fighter]['advantages']
                if fighter_advantages > max_advantages:
                    max_advantages = fighter_advantages
                    winner = fighter
    
    if winner is None:
        winner = 'draw'
    
    score_data['winner'] = winner
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)
    
    match_timer.stop()
    
    # Save match log
    save_match_log(score_data)
    
    return winner

def log_gesture(player, gesture, player_score):
    """Log a gesture event"""
    score_data = get_score_json()
    
    gesture_event = {
        'timestamp': datetime.now().isoformat(),
        'player': player,
        'gesture': gesture,
        'player_score': player_score.copy(),
        'timer': match_timer.get_elapsed_time()
    }
    
    if 'gesture_history' not in score_data:
        score_data['gesture_history'] = []
    
    score_data['gesture_history'].append(gesture_event)
    
    with open(SCORE_FILE, 'w') as f:
        json.dump(score_data, f, indent=2)

def save_match_log(score_data):
    """Save match log to separate file"""
    if not os.path.exists(MATCH_LOG_FILE):
        match_logs = []
    else:
        with open(MATCH_LOG_FILE, 'r') as f:
            match_logs = json.load(f)
    
    # Add match to log
    match_log = {
        'match_id': f"match_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'start_time': score_data.get('match_start_time'),
        'end_time': score_data.get('match_end_time'),
        'duration': score_data.get('timer'),
        'single_belt_score': score_data['single_belt_fighter'],
        'dual_belt_score': score_data['dual_belt_fighter'],
        'winner': score_data.get('winner'),
        'gesture_history': score_data.get('gesture_history', [])
    }
    
    match_logs.append(match_log)
    
    with open(MATCH_LOG_FILE, 'w') as f:
        json.dump(match_logs, f, indent=2)

def get_match_history():
    """Get history of all matches"""
    if not os.path.exists(MATCH_LOG_FILE):
        return []
    
    with open(MATCH_LOG_FILE, 'r') as f:
        return json.load(f)

def get_current_match_state():
    """Get current match state with timer"""
    score_data = get_score_json()
    score_data['timer'] = match_timer.get_elapsed_time()
    return score_data

def process_finger_count(finger_count, referee_arm):
    """Process finger count and award points"""
    score_data = get_score_json()
    
    # Only process during active match
    if score_data['state'] == 'combate':
        if finger_count in [1, 2, 3, 4] and referee_arm is not None:
            award_points_by_fingers(finger_count, referee_arm)
            return f'{finger_count} points awarded'
        else:
            return f'Finger count {finger_count} ignored - no valid referee arm detected'
    else:
        return f'Finger count {finger_count} ignored - match not active' 

def process_referee_gesture(gesture, confidence):
    """
    Process referee gestures for automatic match control
    """
    try:
        if confidence < 0.6:  # Minimum confidence threshold
            return False, "Low confidence gesture"
        
        current_state = get_current_match_state()
        
        if gesture == 'start_match':
            if current_state['state'] == 'ready':
                start_match()
                return True, "Match started automatically"
            else:
                return False, "Match already in progress"
        
        elif gesture == 'stop_match':
            if current_state['state'] == 'combate':
                end_match()
                return True, "Match ended automatically"
            else:
                return False, "Match not in progress"
        
        elif gesture == 'pause_match':
            if current_state['state'] == 'combate':
                pause_match()
                return True, "Match paused automatically"
            else:
                return False, "Match not in progress"
        
        elif gesture == 'fighters_to_center':
            if current_state['state'] == 'combate':
                # This could trigger a special state or notification
                return True, "Fighters called to center"
            else:
                return False, "Match not in progress"
        
        return False, "Unknown gesture"
        
    except Exception as e:
        print(f"Error processing referee gesture: {e}")
        return False, f"Error: {str(e)}"

def auto_advantage_detection(finger_count, referee_arm):
    """
    Automatic advantage detection when 1 finger is raised
    """
    try:
        if finger_count == 1:
            # Award advantage
            if referee_arm == "left":
                player = "dual_belt_fighter"
            else:
                player = "single_belt_fighter"
            
            # Check if match is in progress
            current_state = get_current_match_state()
            if current_state['state'] == 'combate':
                update_score(player, "advantage")
                return True, f"Advantage awarded to {player}"
            else:
                return False, "Match not in progress"
        
        return False, "No advantage detected"
        
    except Exception as e:
        print(f"Error in auto advantage detection: {e}")
        return False, f"Error: {str(e)}"

def get_match_status():
    """
    Get comprehensive match status including timer and state
    """
    try:
        score_data = get_score_json()
        current_state = get_current_match_state()
        
        return {
            'state': current_state['state'],
            'timer': score_data['timer'],
            'single_belt_fighter': score_data['single_belt_fighter'],
            'dual_belt_fighter': score_data['dual_belt_fighter'],
            'match_start_time': score_data.get('match_start_time'),
            'match_end_time': score_data.get('match_end_time'),
            'winner': score_data.get('winner'),
            'is_running': match_timer.is_running,
            'is_paused': match_timer.is_paused
        }
        
    except Exception as e:
        print(f"Error getting match status: {e}")
        return {
            'state': 'error',
            'timer': '00:00',
            'single_belt_fighter': {'points': 0, 'advantages': 0},
            'dual_belt_fighter': {'points': 0, 'advantages': 0},
            'error': str(e)
        } 