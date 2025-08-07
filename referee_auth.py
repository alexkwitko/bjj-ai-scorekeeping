"""
Referee Authentication System for BJJ AI Scorekeeping
Provides secure authentication and authorization for referees
"""

import hashlib
import secrets
import jwt
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import bcrypt
from database_manager import DatabaseManager
import logging

class RefereeAuthenticationError(Exception):
    """Custom exception for authentication errors"""
    pass

class RefereeAuthSystem:
    """
    Handles referee authentication, authorization, and session management
    """
    
    def __init__(self, db_manager: DatabaseManager = None, secret_key: str = None):
        self.db_manager = db_manager
        self.secret_key = secret_key or secrets.token_urlsafe(32)
        self.active_sessions = {}  # In-memory session storage
        self.logger = logging.getLogger(__name__)
        
        # Token expiration times
        self.access_token_expiry = timedelta(hours=2)   # Access tokens expire in 2 hours
        self.refresh_token_expiry = timedelta(days=7)   # Refresh tokens expire in 7 days
        self.session_timeout = timedelta(hours=4)       # Sessions timeout after 4 hours
        
    def create_referee_account(self, 
                              username: str, 
                              email: str, 
                              password: str, 
                              full_name: str, 
                              certification_level: str = 'local') -> bool:
        """
        Create a new referee account
        """
        if not self.db_manager:
            raise RefereeAuthenticationError("Database manager not available")
        
        try:
            # Check if username or email already exists
            existing_check = self.db_manager.execute_query(
                "SELECT id FROM referees WHERE username = %s OR email = %s",
                (username, email)
            )
            
            if existing_check:
                raise RefereeAuthenticationError("Username or email already exists")
            
            # Hash password
            password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
            
            # Insert new referee
            self.db_manager.execute_query(
                """
                INSERT INTO referees (username, email, full_name, password_hash, certification_level)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (username, email, full_name, password_hash, certification_level),
                fetch=False
            )
            
            self.logger.info(f"Created referee account: {username} ({certification_level})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create referee account: {e}")
            raise RefereeAuthenticationError(f"Account creation failed: {e}")
    
    def authenticate_referee(self, username: str, password: str) -> Dict[str, any]:
        """
        Authenticate a referee and create session tokens
        """
        if not self.db_manager:
            raise RefereeAuthenticationError("Database manager not available")
        
        try:
            # Get referee record
            referee_data = self.db_manager.execute_query(
                """
                SELECT id, username, email, full_name, password_hash, certification_level, is_active
                FROM referees WHERE username = %s AND is_active = TRUE
                """,
                (username,)
            )
            
            if not referee_data:
                raise RefereeAuthenticationError("Invalid username or password")
            
            referee = dict(referee_data[0])
            
            # Verify password
            if not bcrypt.checkpw(password.encode('utf-8'), referee['password_hash'].encode('utf-8')):
                raise RefereeAuthenticationError("Invalid username or password")
            
            # Update last login
            self.db_manager.execute_query(
                "UPDATE referees SET last_login = NOW() WHERE id = %s",
                (referee['id'],),
                fetch=False
            )
            
            # Generate session tokens
            session_data = self.create_session_tokens(referee)
            
            # Store session
            session_id = session_data['session_id']
            self.active_sessions[session_id] = {
                'referee_id': referee['id'],
                'username': referee['username'],
                'certification_level': referee['certification_level'],
                'login_time': datetime.now(),
                'last_activity': datetime.now(),
                'ip_address': None  # Will be set by the route handler
            }
            
            self.logger.info(f"Referee authenticated: {username}")
            
            return {
                'success': True,
                'referee': {
                    'id': referee['id'],
                    'username': referee['username'],
                    'email': referee['email'],
                    'full_name': referee['full_name'],
                    'certification_level': referee['certification_level']
                },
                'tokens': session_data
            }
            
        except RefereeAuthenticationError:
            raise
        except Exception as e:
            self.logger.error(f"Authentication error: {e}")
            raise RefereeAuthenticationError(f"Authentication failed: {e}")
    
    def create_session_tokens(self, referee: Dict) -> Dict[str, str]:
        """
        Create JWT access and refresh tokens
        """
        session_id = secrets.token_urlsafe(32)
        now = datetime.now()
        
        # Access token payload
        access_payload = {
            'referee_id': referee['id'],
            'username': referee['username'],
            'certification_level': referee['certification_level'],
            'session_id': session_id,
            'type': 'access',
            'iat': now,
            'exp': now + self.access_token_expiry
        }
        
        # Refresh token payload
        refresh_payload = {
            'referee_id': referee['id'],
            'session_id': session_id,
            'type': 'refresh',
            'iat': now,
            'exp': now + self.refresh_token_expiry
        }
        
        # Generate tokens
        access_token = jwt.encode(access_payload, self.secret_key, algorithm='HS256')
        refresh_token = jwt.encode(refresh_payload, self.secret_key, algorithm='HS256')
        
        return {
            'access_token': access_token,
            'refresh_token': refresh_token,
            'session_id': session_id,
            'expires_in': int(self.access_token_expiry.total_seconds()),
            'token_type': 'Bearer'
        }
    
    def verify_token(self, token: str) -> Dict[str, any]:
        """
        Verify and decode a JWT token
        """
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            session_id = payload.get('session_id')
            
            # Check if session is still active
            if session_id in self.active_sessions:
                session = self.active_sessions[session_id]
                
                # Check session timeout
                if datetime.now() - session['last_activity'] > self.session_timeout:
                    self.logout_referee(session_id)
                    raise RefereeAuthenticationError("Session expired")
                
                # Update last activity
                session['last_activity'] = datetime.now()
                
                return {
                    'valid': True,
                    'payload': payload,
                    'session': session
                }
            else:
                raise RefereeAuthenticationError("Session not found")
                
        except jwt.ExpiredSignatureError:
            raise RefereeAuthenticationError("Token expired")
        except jwt.InvalidTokenError as e:
            raise RefereeAuthenticationError(f"Invalid token: {e}")
    
    def refresh_access_token(self, refresh_token: str) -> Dict[str, str]:
        """
        Generate new access token using refresh token
        """
        try:
            payload = jwt.decode(refresh_token, self.secret_key, algorithms=['HS256'])
            
            if payload.get('type') != 'refresh':
                raise RefereeAuthenticationError("Invalid token type")
            
            session_id = payload.get('session_id')
            
            if session_id not in self.active_sessions:
                raise RefereeAuthenticationError("Session not found")
            
            # Get referee data
            referee_id = payload.get('referee_id')
            referee_data = self.db_manager.execute_query(
                "SELECT id, username, certification_level FROM referees WHERE id = %s AND is_active = TRUE",
                (referee_id,)
            )
            
            if not referee_data:
                raise RefereeAuthenticationError("Referee not found")
            
            referee = dict(referee_data[0])
            
            # Generate new access token
            new_tokens = self.create_session_tokens(referee)
            
            # Update session
            self.active_sessions[session_id]['last_activity'] = datetime.now()
            
            return new_tokens
            
        except jwt.ExpiredSignatureError:
            raise RefereeAuthenticationError("Refresh token expired")
        except jwt.InvalidTokenError as e:
            raise RefereeAuthenticationError(f"Invalid refresh token: {e}")
    
    def logout_referee(self, session_id: str) -> bool:
        """
        Logout referee and invalidate session
        """
        try:
            if session_id in self.active_sessions:
                username = self.active_sessions[session_id]['username']
                del self.active_sessions[session_id]
                self.logger.info(f"Referee logged out: {username}")
                return True
            return False
        except Exception as e:
            self.logger.error(f"Logout error: {e}")
            return False
    
    def authorize_action(self, token: str, required_level: str = 'local') -> Dict[str, any]:
        """
        Check if referee is authorized for a specific action
        """
        try:
            token_data = self.verify_token(token)
            
            if not token_data['valid']:
                raise RefereeAuthenticationError("Invalid token")
            
            certification_level = token_data['payload'].get('certification_level')
            
            # Define authorization hierarchy
            level_hierarchy = {
                'local': 1,
                'regional': 2,
                'national': 3,
                'international': 4
            }
            
            user_level = level_hierarchy.get(certification_level, 0)
            required_level_value = level_hierarchy.get(required_level, 999)
            
            if user_level >= required_level_value:
                return {
                    'authorized': True,
                    'referee_data': token_data['payload'],
                    'session_data': token_data['session']
                }
            else:
                raise RefereeAuthenticationError(f"Insufficient authorization level. Required: {required_level}, Has: {certification_level}")
                
        except RefereeAuthenticationError:
            raise
        except Exception as e:
            raise RefereeAuthenticationError(f"Authorization check failed: {e}")
    
    def get_active_sessions(self) -> List[Dict[str, any]]:
        """
        Get list of active referee sessions
        """
        sessions = []
        current_time = datetime.now()
        
        for session_id, session_data in self.active_sessions.items():
            # Remove expired sessions
            if current_time - session_data['last_activity'] > self.session_timeout:
                continue
                
            sessions.append({
                'session_id': session_id[:8] + '...',  # Truncated for security
                'username': session_data['username'],
                'certification_level': session_data['certification_level'],
                'login_time': session_data['login_time'].isoformat(),
                'last_activity': session_data['last_activity'].isoformat(),
                'duration': str(current_time - session_data['login_time'])
            })
        
        return sessions
    
    def cleanup_expired_sessions(self):
        """
        Remove expired sessions from memory
        """
        current_time = datetime.now()
        expired_sessions = []
        
        for session_id, session_data in self.active_sessions.items():
            if current_time - session_data['last_activity'] > self.session_timeout:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            username = self.active_sessions[session_id]['username']
            del self.active_sessions[session_id]
            self.logger.info(f"Expired session removed: {username}")
        
        return len(expired_sessions)
    
    def change_password(self, referee_id: str, current_password: str, new_password: str) -> bool:
        """
        Change referee password
        """
        if not self.db_manager:
            raise RefereeAuthenticationError("Database manager not available")
        
        try:
            # Get current password hash
            referee_data = self.db_manager.execute_query(
                "SELECT password_hash FROM referees WHERE id = %s AND is_active = TRUE",
                (referee_id,)
            )
            
            if not referee_data:
                raise RefereeAuthenticationError("Referee not found")
            
            current_hash = referee_data[0]['password_hash']
            
            # Verify current password
            if not bcrypt.checkpw(current_password.encode('utf-8'), current_hash.encode('utf-8')):
                raise RefereeAuthenticationError("Current password is incorrect")
            
            # Hash new password
            new_hash = bcrypt.hashpw(new_password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
            
            # Update password
            self.db_manager.execute_query(
                "UPDATE referees SET password_hash = %s WHERE id = %s",
                (new_hash, referee_id),
                fetch=False
            )
            
            self.logger.info(f"Password changed for referee: {referee_id}")
            return True
            
        except RefereeAuthenticationError:
            raise
        except Exception as e:
            self.logger.error(f"Password change error: {e}")
            raise RefereeAuthenticationError(f"Password change failed: {e}")


def require_auth(required_level: str = 'local'):
    """
    Decorator to require authentication for routes
    """
    from functools import wraps
    from flask import request, jsonify, current_app
    
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            try:
                # Get token from Authorization header
                auth_header = request.headers.get('Authorization')
                if not auth_header or not auth_header.startswith('Bearer '):
                    return jsonify({'error': 'Authentication required', 'status': 'unauthorized'}), 401
                
                token = auth_header.split(' ')[1]
                
                # Get auth system from app context
                auth_system = current_app.auth_system
                
                # Authorize action
                auth_result = auth_system.authorize_action(token, required_level)
                
                # Add referee data to request context
                request.referee_data = auth_result['referee_data']
                request.session_data = auth_result['session_data']
                
                return f(*args, **kwargs)
                
            except RefereeAuthenticationError as e:
                return jsonify({'error': str(e), 'status': 'unauthorized'}), 401
            except Exception as e:
                return jsonify({'error': 'Authentication error', 'status': 'error'}), 500
                
        return decorated_function
    return decorator