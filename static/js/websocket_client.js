/**
 * WebSocket Client for BJJ AI Scorekeeping System
 * Handles real-time updates via Socket.IO
 */

class BJJWebSocketClient {
    constructor(clientType = 'display') {
        this.socket = null;
        this.clientType = clientType;
        this.connectionStatus = 'disconnected';
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 10;
        this.reconnectDelay = 1000; // Start with 1 second
        
        this.callbacks = {
            'connected': [],
            'disconnected': [],
            'score_update': [],
            'match_state_update': [],
            'gesture_confirmation': [],
            'fighter_update': [],
            'notification': [],
            'database_status': []
        };
        
        this.init();
    }
    
    init() {
        try {
            // Initialize Socket.IO connection
            this.socket = io({
                'auth': {
                    'type': this.clientType
                },
                'autoConnect': true,
                'reconnection': true,
                'reconnectionAttempts': this.maxReconnectAttempts,
                'reconnectionDelay': this.reconnectDelay
            });
            
            this.setupEventHandlers();
            console.log('🔌 WebSocket client initialized');
        } catch (error) {
            console.error('❌ WebSocket initialization failed:', error);
            this.handleConnectionError(error);
        }
    }
    
    setupEventHandlers() {
        // Connection events
        this.socket.on('connect', () => {
            this.connectionStatus = 'connected';
            this.reconnectAttempts = 0;
            console.log('✅ WebSocket connected');
            this.showConnectionStatus('Connected', 'success');
            this.trigger('connected');
        });
        
        this.socket.on('disconnect', (reason) => {
            this.connectionStatus = 'disconnected';
            console.log('❌ WebSocket disconnected:', reason);
            this.showConnectionStatus('Disconnected', 'error');
            this.trigger('disconnected', reason);
        });
        
        this.socket.on('connect_error', (error) => {
            this.connectionStatus = 'error';
            this.reconnectAttempts++;
            console.error('🔄 WebSocket connection error:', error);
            this.handleConnectionError(error);
        });
        
        // Welcome message
        this.socket.on('connected', (data) => {
            console.log('👋 Server welcome:', data);
            this.showConnectionStatus(`Connected as ${data.client_type}`, 'success');
        });
        
        // Competition data events
        this.socket.on('score_update', (data) => {
            console.log('📊 Score update received:', data);
            this.trigger('score_update', data);
        });
        
        this.socket.on('match_state_update', (data) => {
            console.log('🏁 Match state update:', data);
            this.trigger('match_state_update', data);
        });
        
        this.socket.on('gesture_confirmation', (data) => {
            console.log('✋ Gesture confirmation:', data);
            this.trigger('gesture_confirmation', data);
        });
        
        this.socket.on('fighter_update', (data) => {
            console.log('🥋 Fighter update:', data);
            this.trigger('fighter_update', data);
        });
        
        // System events
        this.socket.on('notification', (data) => {
            console.log('📢 System notification:', data);
            this.showNotification(data.message, data.notification_type);
            this.trigger('notification', data);
        });
        
        this.socket.on('database_status', (data) => {
            console.log('💾 Database status:', data);
            this.showDatabaseStatus(data.data);
            this.trigger('database_status', data);
        });
    }
    
    // Event system
    on(event, callback) {
        if (this.callbacks[event]) {
            this.callbacks[event].push(callback);
        }
    }
    
    off(event, callback) {
        if (this.callbacks[event]) {
            const index = this.callbacks[event].indexOf(callback);
            if (index > -1) {
                this.callbacks[event].splice(index, 1);
            }
        }
    }
    
    trigger(event, data = null) {
        if (this.callbacks[event]) {
            this.callbacks[event].forEach(callback => {
                try {
                    callback(data);
                } catch (error) {
                    console.error(`Error in ${event} callback:`, error);
                }
            });
        }
    }
    
    // Utility methods
    joinMatch(matchId) {
        if (this.socket && this.connectionStatus === 'connected') {
            this.socket.emit('join_match', { match_id: matchId });
        }
    }
    
    requestCurrentState() {
        if (this.socket && this.connectionStatus === 'connected') {
            this.socket.emit('request_current_state');
        }
    }
    
    // UI feedback methods
    showConnectionStatus(message, type) {
        const statusElement = document.getElementById('websocket-status');
        if (statusElement) {
            const badgeClass = type === 'success' ? 'bg-success' : 
                             type === 'error' ? 'bg-danger' : 'bg-warning';
            statusElement.innerHTML = `<span class="badge ${badgeClass}">🔌 ${message}</span>`;
        }
    }
    
    showNotification(message, type) {
        // Create toast notification
        const toastContainer = this.getOrCreateToastContainer();
        const toast = this.createToast(message, type);
        toastContainer.appendChild(toast);
        
        // Show toast
        const bsToast = new bootstrap.Toast(toast, {
            autohide: true,
            delay: type === 'error' ? 8000 : 5000
        });
        bsToast.show();
        
        // Remove after showing
        toast.addEventListener('hidden.bs.toast', () => {
            toast.remove();
        });
    }
    
    showDatabaseStatus(statusData) {
        const dbElement = document.getElementById('database-status');
        if (dbElement) {
            const status = statusData.connected ? '✅ Connected' : '❌ Disconnected';
            const type = statusData.connected ? 'success' : 'warning';
            dbElement.innerHTML = `<span class="badge bg-${type}">💾 ${status} (${statusData.type})</span>`;
        }
    }
    
    getOrCreateToastContainer() {
        let container = document.getElementById('toast-container');
        if (!container) {
            container = document.createElement('div');
            container.id = 'toast-container';
            container.className = 'toast-container position-fixed top-0 end-0 p-3';
            container.style.zIndex = '9999';
            document.body.appendChild(container);
        }
        return container;
    }
    
    createToast(message, type) {
        const toast = document.createElement('div');
        toast.className = 'toast';
        toast.setAttribute('role', 'alert');
        
        const icon = type === 'success' ? '✅' : 
                    type === 'error' ? '❌' : 
                    type === 'warning' ? '⚠️' : 'ℹ️';
        
        const bgClass = type === 'success' ? 'bg-success' : 
                       type === 'error' ? 'bg-danger' : 
                       type === 'warning' ? 'bg-warning' : 'bg-info';
        
        toast.innerHTML = `
            <div class="toast-header ${bgClass} text-white">
                <strong class="me-auto">${icon} BJJ AI System</strong>
                <small>just now</small>
                <button type="button" class="btn-close btn-close-white" data-bs-dismiss="toast"></button>
            </div>
            <div class="toast-body">
                ${message}
            </div>
        `;
        
        return toast;
    }
    
    handleConnectionError(error) {
        const delay = Math.min(this.reconnectDelay * Math.pow(2, this.reconnectAttempts), 30000);
        this.showConnectionStatus(`Reconnecting... (${this.reconnectAttempts}/${this.maxReconnectAttempts})`, 'warning');
        
        if (this.reconnectAttempts >= this.maxReconnectAttempts) {
            this.showConnectionStatus('Connection failed', 'error');
            this.showNotification('WebSocket connection failed after multiple attempts. Some features may not work in real-time.', 'error');
        }
    }
    
    // Connection status getter
    isConnected() {
        return this.connectionStatus === 'connected';
    }
    
    getConnectionStatus() {
        return this.connectionStatus;
    }
    
    // Cleanup
    disconnect() {
        if (this.socket) {
            this.socket.disconnect();
        }
    }
}

// Export for use in other scripts
window.BJJWebSocketClient = BJJWebSocketClient;