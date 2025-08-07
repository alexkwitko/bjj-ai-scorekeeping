
class IBJJFScoring:
    """Official IBJJF scoring rules"""
    
    VALID_POINTS = {
        2: ["Takedown", "Sweep", "Knee on belly"],
        3: ["Guard pass", "Back control"],
        4: ["Mount", "Back mount with hooks"]
    }
    
    ADVANTAGES = [
        "Near submission",
        "Near guard pass", 
        "Near sweep",
        "Near takedown"
    ]
    
    PENALTIES = {
        1: "Stalling",
        2: "Fleeing mat", 
        3: "Illegal grip",
        4: "Serious foul"
    }
    
    def __init__(self):
        self.score_blue = 0
        self.score_white = 0
        self.advantages_blue = 0
        self.advantages_white = 0
        self.penalties_blue = 0
        self.penalties_white = 0
        
    def award_points(self, points, fighter):
        """Award points following IBJJF rules"""
        if points not in [2, 3, 4]:
            return False  # Invalid points
            
        if fighter == 'blue':
            self.score_blue += points
        else:
            self.score_white += points
            
        return True
    
    def award_advantage(self, fighter):
        """Award advantage"""
        if fighter == 'blue':
            self.advantages_blue += 1
        else:
            self.advantages_white += 1
    
    def give_penalty(self, fighter):
        """Give penalty (opponent gets advantage)"""
        if fighter == 'blue':
            self.penalties_blue += 1
            self.advantages_white += 1  # Opponent gets advantage
        else:
            self.penalties_white += 1
            self.advantages_blue += 1
    
    def get_winner(self):
        """Determine winner by IBJJF rules"""
        # Points first
        if self.score_blue > self.score_white:
            return 'blue'
        elif self.score_white > self.score_blue:
            return 'white'
            
        # Then advantages
        if self.advantages_blue > self.advantages_white:
            return 'blue'
        elif self.advantages_white > self.advantages_blue:
            return 'white'
            
        # Then penalties (less is better)
        if self.penalties_blue < self.penalties_white:
            return 'blue'
        elif self.penalties_white < self.penalties_blue:
            return 'white'
            
        return 'draw'  # Referee decision needed
