# Simple analyze_frame route replacement
@app.route('/analyze_frame_simple', methods=['POST'])
def analyze_simple():
    """Simple analyze frame for finger counting and referee arm detection"""
    try:
        # Get image data from request
        image_data = request.json['image']
        # Remove data URL prefix
        image_data = image_data.split(',')[1]
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Direct analysis without complex systems
        analysis = analyze_frame(image)
        
        # Simple response
        response_data = {
            'finger_counts': analysis['finger_counts'],
            'referee_arm': analysis['referee_arm'],
            'arm_confidence': float(analysis['arm_confidence']) if analysis['arm_confidence'] else 0.0,
            'fighter_positions': analysis['fighter_positions'],
            'status': 'success'
        }
        
        print(f"📊 Simple Analysis Result: {response_data}")
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"❌ Error in simple analysis: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'error': str(e),
            'finger_counts': [],
            'referee_arm': None,
            'arm_confidence': 0.0,
            'fighter_positions': {}
        })
