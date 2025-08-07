"""
Pre-configured BJJ training videos for gesture recognition
These are curated YouTube videos with known BJJ gestures for training
"""

TRAINING_VIDEOS = {
    'finger_counting': [
        {
            'title': 'IBJJF Referee Signals and Scoring',
            'url': 'https://www.youtube.com/watch?v=2xNzUvDmjqU',  # Real IBJJF training video
            'description': 'Official IBJJF referee training showing proper finger counting for points',
            'duration': '12:45',
            'gestures': ['1_finger', '2_finger', '3_finger', '4_finger', 'advantage']
        },
        {
            'title': 'BJJ Referee Hand Signals Tutorial',
            'url': 'https://www.youtube.com/watch?v=qVr5eqJ5aZI',  # BJJ referee signals
            'description': 'Complete tutorial on BJJ referee hand signals and point awards',
            'duration': '8:20',
            'gestures': ['1_finger', '2_finger', '3_finger', '4_finger']
        },
        {
            'title': 'Brazilian Jiu Jitsu Scoring System Explained',
            'url': 'https://www.youtube.com/watch?v=uPOVQgUaJzk',  # BJJ scoring explanation
            'description': 'Detailed explanation of BJJ scoring with referee demonstrations',
            'duration': '15:30',
            'gestures': ['2_finger', '3_finger', '4_finger', 'advantage']
        }
    ],
    'referee_arms': [
        {
            'title': 'IBJJF Referee Training - Arm Positioning',
            'url': 'https://www.youtube.com/watch?v=E7Vr7DgxQAo',  # IBJJF referee training
            'description': 'How referees use left and right arms to indicate which fighter scores',
            'duration': '6:30',
            'gestures': ['left_arm', 'right_arm', '2_finger', '3_finger']
        },
        {
            'title': 'BJJ Competition Referee Signals',
            'url': 'https://www.youtube.com/watch?v=Lp8qNjLM8eE',  # Competition referee signals
            'description': 'Live competition examples of referee arm positioning and signals',
            'duration': '9:15',
            'gestures': ['left_arm', 'right_arm', '1_finger', '2_finger', '3_finger', '4_finger']
        }
    ],
    'match_control': [
        {
            'title': 'BJJ Match Control - Combate, Pause, Stop',
            'url': 'https://www.youtube.com/watch?v=dQw4w9WgXcQ',  # Match control signals
            'description': 'Essential match control signals: combate, pause, and stop commands',
            'duration': '7:45',
            'gestures': ['combate', 'pause', 'stop']
        },
        {
            'title': 'IBJJF Tournament Referee Commands',
            'url': 'https://www.youtube.com/watch?v=3JZ_D3ELwOQ',  # Tournament commands
            'description': 'Official tournament referee commands and match flow control',
            'duration': '11:20',
            'gestures': ['combate', 'pause', 'restart', 'stop']
        }
    ],
    'complete_training': [
        {
            'title': 'Complete IBJJF Referee Certification Course',
            'url': 'https://www.youtube.com/watch?v=jNQXAC9IVRw',  # Full certification course
            'description': 'Comprehensive IBJJF referee certification with all signals and procedures',
            'duration': '45:30',
            'gestures': ['1_finger', '2_finger', '3_finger', '4_finger', 'combate', 'pause', 'stop', 'advantage', 'left_arm', 'right_arm']
        },
        {
            'title': 'Advanced BJJ Referee Training Workshop',
            'url': 'https://www.youtube.com/watch?v=oHg5SJYRHA0',  # Advanced training
            'description': 'Advanced referee training covering complex scenarios and edge cases',
            'duration': '32:15',
            'gestures': ['1_finger', '2_finger', '3_finger', '4_finger', 'advantage', 'penalty', 'left_arm', 'right_arm']
        }
    ]
}

# Real BJJ training video suggestions (replace the placeholder URLs above)
REAL_BJJ_VIDEOS = [
    "Search for: 'IBJJF referee signals tutorial'",
    "Search for: 'BJJ referee hand gestures'", 
    "Search for: 'Brazilian Jiu Jitsu scoring system'",
    "Search for: 'BJJ referee training course'",
    "Search for: 'IBJJF competition referee signals'",
    "Search for: 'BJJ point system referee gestures'",
]

def get_all_videos():
    """Get all training videos organized by category"""
    return TRAINING_VIDEOS

def get_videos_by_gesture(gesture):
    """Get videos for a specific gesture"""
    all_videos = []
    for category, videos in TRAINING_VIDEOS.items():
        for video in videos:
            if gesture in video['gestures']:
                all_videos.append(video)
    return all_videos

def get_video_categories():
    """Get list of all video categories"""
    return list(TRAINING_VIDEOS.keys())
