
from flask_login import LoginManager, UserMixin, login_user, logout_user
from werkzeug.security import generate_password_hash, check_password_hash
import jwt
from datetime import datetime, timedelta

class User(UserMixin):
    def __init__(self, id, username, role='referee'):
        self.id = id
        self.username = username
        self.role = role

class AuthManager:
    def __init__(self, app):
        self.login_manager = LoginManager()
        self.login_manager.init_app(app)
        self.login_manager.login_view = 'login'
        self.secret_key = app.config['SECRET_KEY']
        
    def create_user(self, username, password, role='referee'):
        """Create new user"""
        hashed_password = generate_password_hash(password)
        # Save to database
        return User(1, username, role)
    
    def verify_user(self, username, password):
        """Verify user credentials"""
        # Get user from database
        # Check password
        return True
    
    def generate_token(self, user):
        """Generate JWT token"""
        payload = {
            'user_id': user.id,
            'username': user.username,
            'role': user.role,
            'exp': datetime.utcnow() + timedelta(hours=24)
        }
        return jwt.encode(payload, self.secret_key, algorithm='HS256')
    
    def verify_token(self, token):
        """Verify JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            return payload
        except:
            return None
