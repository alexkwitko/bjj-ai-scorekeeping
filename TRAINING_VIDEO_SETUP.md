# BJJ Training Video Setup

## Current Status
The system is configured with **placeholder training videos**. To use real BJJ training videos:

## How to Add Real Videos

1. **Find Real BJJ Training Videos on YouTube:**
   - Search for: "IBJJF referee signals tutorial"
   - Search for: "BJJ referee hand gestures" 
   - Search for: "Brazilian Jiu Jitsu scoring system"
   - Search for: "BJJ referee training course"
   - Search for: "IBJJF competition referee signals"

2. **Update the URLs:**
   - Edit `training_videos.py`
   - Replace the example URLs with real YouTube URLs
   - Example: Change `https://www.youtube.com/watch?v=example1` to actual video URL

3. **Test the Downloads:**
   - Go to Admin Panel (`/admin`)
   - Select a training video
   - Choose the appropriate gesture label
   - Click "Download & Train"

## Current Categories

- **Finger Counting**: Videos showing referees counting 1-4 fingers
- **Referee Arms**: Videos showing left/right arm positioning
- **Match Control**: Combate, pause, stop signals
- **Complete Training**: Comprehensive referee training

## For Development/Testing

The system works with the placeholder URLs for testing the interface, but you'll need real BJJ videos for actual training data.
