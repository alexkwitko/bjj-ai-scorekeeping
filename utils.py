import os
import cv2
import subprocess
import shutil
from pathlib import Path
from werkzeug.utils import secure_filename
import mediapipe as mp
import numpy as np
from PIL import Image

VIDEO_PATH = 'gesture_data/videos'
FRAME_PATH = 'gesture_data/frames'

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

def handle_youtube(url, label):
    """Download YouTube video using yt-dlp"""
    os.makedirs(VIDEO_PATH, exist_ok=True)
    
    # Generate filename from URL and label
    url_hash = str(hash(url))[-8:]  # Use last 8 chars of hash
    filename = f"{label}_{url_hash}.mp4"
    out_path = os.path.join(VIDEO_PATH, filename)
    
    # Download using yt-dlp
    cmd = [
        "yt-dlp",
        "-f", "best[height<=720]",  # Limit to 720p for processing speed
        "-o", out_path,
        url
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise Exception(f"Failed to download video: {result.stderr}")
    
    return filename

def handle_upload(file, label):
    """Handle uploaded video file"""
    os.makedirs(VIDEO_PATH, exist_ok=True)
    
    # Secure filename and add label prefix
    filename = secure_filename(file.filename)
    safe_label = secure_filename(label)
    final_filename = f"{safe_label}_{filename}"
    filepath = os.path.join(VIDEO_PATH, final_filename)
    
    # Save file
    file.save(filepath)
    return final_filename

def extract_frames(label, frame_interval=5, crop_hands=True):
    """Extract frames from videos with given label"""
    input_dir = VIDEO_PATH
    output_dir = os.path.join(FRAME_PATH, label)
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all videos with this label
    label_videos = [f for f in os.listdir(input_dir) if f.startswith(label) and f.endswith('.mp4')]
    
    if not label_videos:
        raise Exception(f"No videos found for label: {label}")
    
    total_frames = 0
    
    for video_file in label_videos:
        video_path = os.path.join(input_dir, video_file)
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Warning: Could not open video {video_file}")
            continue
        
        frame_id = 0
        saved_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract every nth frame
            if frame_id % frame_interval == 0:
                # Crop hands if requested
                if crop_hands:
                    frame = crop_hand_region(frame)
                
                # Generate filename
                video_name = video_file.replace('.mp4', '')
                out_name = f"{label}_{video_name}_frame{frame_id:06d}.jpg"
                out_path = os.path.join(output_dir, out_name)
                
                # Save frame
                cv2.imwrite(out_path, frame)
                saved_count += 1
            
            frame_id += 1
        
        cap.release()
        total_frames += saved_count
        print(f"Extracted {saved_count} frames from {video_file}")
    
    return total_frames

def crop_hand_region(image):
    """Crop image to focus on hand regions using MediaPipe"""
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect hands
        results = hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            # Get bounding box of all detected hands
            h, w, _ = image.shape
            min_x, min_y = w, h
            max_x, max_y = 0, 0
            
            for hand_landmarks in results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    min_x = min(min_x, x)
                    min_y = min(min_y, y)
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)
            
            # Add padding
            padding = 50
            min_x = max(0, min_x - padding)
            min_y = max(0, min_y - padding)
            max_x = min(w, max_x + padding)
            max_y = min(h, max_y + padding)
            
            # Crop image
            cropped = image[min_y:max_y, min_x:max_x]
            
            # Resize to standard size
            if cropped.size > 0:
                cropped = cv2.resize(cropped, (128, 128))
                return cropped
        
        # If no hands detected, return center crop
        h, w, _ = image.shape
        center_x, center_y = w // 2, h // 2
        crop_size = min(w, h) // 2
        
        min_x = max(0, center_x - crop_size)
        min_y = max(0, center_y - crop_size)
        max_x = min(w, center_x + crop_size)
        max_y = min(h, center_y + crop_size)
        
        cropped = image[min_y:max_y, min_x:max_x]
        if cropped.size > 0:
            cropped = cv2.resize(cropped, (128, 128))
            return cropped
        
        # Fallback: resize original image
        return cv2.resize(image, (128, 128))
        
    except Exception as e:
        print(f"Error cropping hand region: {e}")
        # Fallback: resize original image
        return cv2.resize(image, (128, 128))

def get_video_list():
    """Get list of uploaded videos"""
    if not os.path.exists(VIDEO_PATH):
        return []
    
    videos = []
    for file in os.listdir(VIDEO_PATH):
        if file.endswith('.mp4'):
            file_path = os.path.join(VIDEO_PATH, file)
            size = os.path.getsize(file_path)
            videos.append({
                'name': file,
                'size': size,
                'size_mb': round(size / (1024 * 1024), 2)
            })
    
    return sorted(videos, key=lambda x: x['name'])

def get_frame_list(label):
    """Get list of frames for a specific label"""
    label_path = os.path.join(FRAME_PATH, label)
    if not os.path.exists(label_path):
        return []
    
    frames = []
    for file in os.listdir(label_path):
        if file.endswith('.jpg'):
            file_path = os.path.join(label_path, file)
            size = os.path.getsize(file_path)
            frames.append({
                'name': file,
                'size': size,
                'size_kb': round(size / 1024, 2)
            })
    
    return sorted(frames, key=lambda x: x['name'])

def delete_frame(label, frame_name):
    """Delete a specific frame"""
    frame_path = os.path.join(FRAME_PATH, label, frame_name)
    if os.path.exists(frame_path):
        os.remove(frame_path)
        return True
    return False

def rename_label(old_label, new_label):
    """Rename a label folder"""
    old_path = os.path.join(FRAME_PATH, old_label)
    new_path = os.path.join(FRAME_PATH, new_label)
    
    if os.path.exists(old_path) and not os.path.exists(new_path):
        os.rename(old_path, new_path)
        return True
    return False

def merge_labels(source_label, target_label):
    """Merge frames from source label into target label"""
    source_path = os.path.join(FRAME_PATH, source_label)
    target_path = os.path.join(FRAME_PATH, target_label)
    
    if not os.path.exists(source_path) or not os.path.exists(target_path):
        return False
    
    # Move all files from source to target
    for file in os.listdir(source_path):
        if file.endswith('.jpg'):
            source_file = os.path.join(source_path, file)
            target_file = os.path.join(target_path, file)
            
            # Handle filename conflicts
            if os.path.exists(target_file):
                base, ext = os.path.splitext(file)
                counter = 1
                while os.path.exists(target_file):
                    new_name = f"{base}_{counter}{ext}"
                    target_file = os.path.join(target_path, new_name)
                    counter += 1
            
            shutil.move(source_file, target_file)
    
    # Remove source directory
    shutil.rmtree(source_path)
    return True 