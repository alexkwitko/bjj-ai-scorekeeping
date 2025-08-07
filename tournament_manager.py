
from datetime import datetime
import uuid

class TournamentManager:
    """Manage BJJ tournaments"""
    
    def __init__(self):
        self.tournaments = {}
        self.matches = {}
        
    def create_tournament(self, name, date, location):
        """Create new tournament"""
        tournament_id = str(uuid.uuid4())
        
        tournament = {
            'id': tournament_id,
            'name': name,
            'date': date,
            'location': location,
            'divisions': {},
            'matches': [],
            'status': 'scheduled',
            'created_at': datetime.now().isoformat()
        }
        
        self.tournaments[tournament_id] = tournament
        return tournament_id
    
    def add_division(self, tournament_id, division_name, weight_class, belt):
        """Add division to tournament"""
        division = {
            'name': division_name,
            'weight_class': weight_class,
            'belt': belt,
            'competitors': [],
            'bracket': None
        }
        
        self.tournaments[tournament_id]['divisions'][division_name] = division
    
    def create_match(self, tournament_id, division, fighter1, fighter2, mat_number):
        """Create a match"""
        match_id = str(uuid.uuid4())
        
        match = {
            'id': match_id,
            'tournament_id': tournament_id,
            'division': division,
            'fighter1': fighter1,
            'fighter2': fighter2,
            'mat_number': mat_number,
            'status': 'pending',
            'score': {'fighter1': 0, 'fighter2': 0},
            'start_time': None,
            'end_time': None,
            'winner': None
        }
        
        self.matches[match_id] = match
        self.tournaments[tournament_id]['matches'].append(match_id)
        
        return match_id
    
    def start_match(self, match_id):
        """Start a match"""
        self.matches[match_id]['status'] = 'active'
        self.matches[match_id]['start_time'] = datetime.now().isoformat()
    
    def end_match(self, match_id, winner):
        """End a match"""
        self.matches[match_id]['status'] = 'completed'
        self.matches[match_id]['end_time'] = datetime.now().isoformat()
        self.matches[match_id]['winner'] = winner
