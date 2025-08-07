"""
YouTube IBJJF Video Scraper
Automatically scrapes real IBJJF matches for training data
"""

import os
import re
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging
import yt_dlp
from pathlib import Path
import cv2
import numpy as np

@dataclass
class IBJJFMatch:
    """Represents an IBJJF match video"""
    video_id: str
    title: str
    url: str
    duration: int
    upload_date: str
    view_count: int
    channel: str
    description: str
    division: Optional[str] = None
    weight_class: Optional[str] = None
    belt_level: Optional[str] = None
    tournament: Optional[str] = None
    year: Optional[int] = None

class YouTubeIBJJFScraper:
    """
    Scrapes YouTube for real IBJJF matches
    Extracts match data for training purposes
    """
    
    def __init__(self, download_dir: str = "ibjjf_videos"):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # IBJJF-related search terms
        self.search_terms = [
            "IBJJF World Championship",
            "IBJJF Pan American",
            "IBJJF European Championship", 
            "IBJJF Brazilian Nationals",
            "IBJJF No Gi World Championship",
            "IBJJF Masters World Championship",
            "IBJJF Referee Seminar",
            "IBJJF Official Match",
            "Brazilian Jiu Jitsu IBJJF",
            "BJJ IBJJF Competition"
        ]
        
        # Official IBJJF channels and sources
        self.official_channels = [
            "IBJJF",
            "International Brazilian Jiu-Jitsu Federation",
            "FloGrappling",
            "BJJ Fanatics",
            "Grappling Insider",
            "Arte Suave"
        ]
        
        # Match metadata patterns
        self.division_patterns = [
            r"Adult|Master|Juvenile|Rooster|Light Feather|Feather|Light|Middle|Medium Heavy|Heavy|Super Heavy|Ultra Heavy"
        ]
        
        self.belt_patterns = [
            r"White Belt|Blue Belt|Purple Belt|Brown Belt|Black Belt"
        ]
        
        # Configure yt-dlp
        self.ydl_opts = {
            'format': 'best[height<=720]',
            'outtmpl': str(self.download_dir / '%(id)s.%(ext)s'),
            'writeinfojson': True,
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['en'],
            'quiet': True,
            'no_warnings': True
        }
    
    def search_ibjjf_videos(self, max_results: int = 50, 
                           days_back: int = 365) -> List[IBJJFMatch]:
        """
        Search YouTube for IBJJF videos
        
        Args:
            max_results: Maximum number of videos to find
            days_back: How many days back to search
            
        Returns:
            List of IBJJF match objects
        """
        
        all_matches = []
        
        for search_term in self.search_terms:
            try:
                matches = self._search_term(search_term, max_results // len(self.search_terms))
                all_matches.extend(matches)
                
                # Rate limiting
                time.sleep(1)
                
            except Exception as e:
                self.logger.error(f"Error searching for '{search_term}': {e}")
        
        # Remove duplicates and sort by relevance
        unique_matches = self._deduplicate_matches(all_matches)
        filtered_matches = self._filter_by_date(unique_matches, days_back)
        
        self.logger.info(f"Found {len(filtered_matches)} unique IBJJF videos")
        return filtered_matches[:max_results]
    
    def _search_term(self, search_term: str, max_results: int) -> List[IBJJFMatch]:
        """Search for a specific term"""
        
        search_opts = {
            **self.ydl_opts,
            'quiet': True,
            'extract_flat': True
        }
        
        matches = []
        
        try:
            with yt_dlp.YoutubeDL(search_opts) as ydl:
                # Search YouTube
                search_query = f"ytsearch{max_results}:{search_term}"
                
                info = ydl.extract_info(search_query, download=False)
                
                if 'entries' not in info:
                    return matches
                
                for entry in info['entries']:
                    if not entry:
                        continue
                    
                    # Get detailed info
                    try:
                        detailed_info = ydl.extract_info(
                            f"https://www.youtube.com/watch?v={entry['id']}", 
                            download=False
                        )
                        
                        match = self._create_match_from_info(detailed_info)
                        if match and self._is_valid_ibjjf_match(match):
                            matches.append(match)
                            
                    except Exception as e:
                        self.logger.debug(f"Error getting details for video {entry.get('id', 'unknown')}: {e}")
                        continue
        
        except Exception as e:
            self.logger.error(f"Search error for '{search_term}': {e}")
        
        return matches
    
    def _create_match_from_info(self, info: Dict) -> Optional[IBJJFMatch]:
        """Create IBJJFMatch object from video info"""
        
        try:
            # Extract metadata
            title = info.get('title', '')
            description = info.get('description', '')
            
            match = IBJJFMatch(
                video_id=info['id'],
                title=title,
                url=f"https://www.youtube.com/watch?v={info['id']}",
                duration=info.get('duration', 0),
                upload_date=info.get('upload_date', ''),
                view_count=info.get('view_count', 0),
                channel=info.get('uploader', ''),
                description=description
            )
            
            # Extract match details from title/description
            match.division = self._extract_division(title, description)
            match.weight_class = self._extract_weight_class(title, description)
            match.belt_level = self._extract_belt_level(title, description)
            match.tournament = self._extract_tournament(title, description)
            match.year = self._extract_year(title, description, info.get('upload_date', ''))
            
            return match
            
        except Exception as e:
            self.logger.debug(f"Error creating match object: {e}")
            return None
    
    def _is_valid_ibjjf_match(self, match: IBJJFMatch) -> bool:
        """Check if this is a valid IBJJF match video"""
        
        # Check duration (at least 2 minutes, max 30 minutes)
        if match.duration < 120 or match.duration > 1800:
            return False
        
        # Check for IBJJF keywords
        text = f"{match.title} {match.description}".lower()
        
        ibjjf_keywords = [
            'ibjjf', 'world championship', 'pan american', 'european championship',
            'brazilian nationals', 'referee', 'official match', 'tournament',
            'jiu jitsu', 'bjj', 'grappling', 'submission', 'gi', 'no gi'
        ]
        
        keyword_count = sum(1 for keyword in ibjjf_keywords if keyword in text)
        
        # Must have at least 2 IBJJF-related keywords
        if keyword_count < 2:
            return False
        
        # Check if from official or known channels
        if match.channel in self.official_channels:
            return True
        
        # Additional quality checks
        if match.view_count < 100:  # Too few views
            return False
        
        return True
    
    def _extract_division(self, title: str, description: str) -> Optional[str]:
        """Extract division from title/description"""
        
        text = f"{title} {description}".lower()
        
        divisions = ['adult', 'master', 'juvenile']
        for division in divisions:
            if division in text:
                return division.title()
        
        return None
    
    def _extract_weight_class(self, title: str, description: str) -> Optional[str]:
        """Extract weight class"""
        
        text = f"{title} {description}".lower()
        
        weight_classes = [
            'rooster', 'light feather', 'feather', 'light', 'middle',
            'medium heavy', 'heavy', 'super heavy', 'ultra heavy'
        ]
        
        for weight_class in weight_classes:
            if weight_class in text:
                return weight_class.title()
        
        return None
    
    def _extract_belt_level(self, title: str, description: str) -> Optional[str]:
        """Extract belt level"""
        
        text = f"{title} {description}".lower()
        
        belts = ['white belt', 'blue belt', 'purple belt', 'brown belt', 'black belt']
        
        for belt in belts:
            if belt in text:
                return belt.title()
        
        return None
    
    def _extract_tournament(self, title: str, description: str) -> Optional[str]:
        """Extract tournament name"""
        
        text = f"{title} {description}"
        
        tournaments = [
            'World Championship', 'Worlds', 'Pan American', 'Pans',
            'European Championship', 'Europeans', 'Brazilian Nationals',
            'No Gi Worlds', 'Masters Worlds'
        ]
        
        for tournament in tournaments:
            if tournament.lower() in text.lower():
                return tournament
        
        return None
    
    def _extract_year(self, title: str, description: str, upload_date: str) -> Optional[int]:
        """Extract year"""
        
        text = f"{title} {description}"
        
        # Look for 4-digit years
        year_match = re.search(r'20\d{2}', text)
        if year_match:
            return int(year_match.group())
        
        # Use upload date
        if upload_date and len(upload_date) >= 4:
            try:
                return int(upload_date[:4])
            except ValueError:
                pass
        
        return None
    
    def _deduplicate_matches(self, matches: List[IBJJFMatch]) -> List[IBJJFMatch]:
        """Remove duplicate matches"""
        
        seen_ids = set()
        unique_matches = []
        
        for match in matches:
            if match.video_id not in seen_ids:
                seen_ids.add(match.video_id)
                unique_matches.append(match)
        
        return unique_matches
    
    def _filter_by_date(self, matches: List[IBJJFMatch], days_back: int) -> List[IBJJFMatch]:
        """Filter matches by date"""
        
        cutoff_date = datetime.now() - timedelta(days=days_back)
        filtered_matches = []
        
        for match in matches:
            try:
                if match.upload_date:
                    upload_date = datetime.strptime(match.upload_date, '%Y%m%d')
                    if upload_date >= cutoff_date:
                        filtered_matches.append(match)
                else:
                    # Keep if no date available
                    filtered_matches.append(match)
            except ValueError:
                # Keep if date parsing fails
                filtered_matches.append(match)
        
        return filtered_matches
    
    def download_match_video(self, match: IBJJFMatch) -> Optional[str]:
        """
        Download a specific match video
        
        Returns:
            Path to downloaded video file, or None if failed
        """
        
        try:
            download_opts = {
                **self.ydl_opts,
                'outtmpl': str(self.download_dir / f"{match.video_id}.%(ext)s")
            }
            
            with yt_dlp.YoutubeDL(download_opts) as ydl:
                ydl.download([match.url])
            
            # Find the downloaded file
            for ext in ['mp4', 'webm', 'mkv']:
                video_path = self.download_dir / f"{match.video_id}.{ext}"
                if video_path.exists():
                    self.logger.info(f"Downloaded: {match.title}")
                    return str(video_path)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error downloading {match.video_id}: {e}")
            return None
    
    def batch_download_matches(self, matches: List[IBJJFMatch], 
                              max_downloads: int = 10) -> List[str]:
        """Download multiple matches"""
        
        downloaded_paths = []
        
        for i, match in enumerate(matches[:max_downloads]):
            self.logger.info(f"Downloading {i+1}/{min(len(matches), max_downloads)}: {match.title}")
            
            video_path = self.download_match_video(match)
            if video_path:
                downloaded_paths.append(video_path)
            
            # Rate limiting
            time.sleep(2)
        
        self.logger.info(f"Downloaded {len(downloaded_paths)} videos successfully")
        return downloaded_paths
    
    def get_match_statistics(self, matches: List[IBJJFMatch]) -> Dict:
        """Get statistics about found matches"""
        
        stats = {
            'total_matches': len(matches),
            'by_tournament': {},
            'by_belt_level': {},
            'by_division': {},
            'by_year': {},
            'total_duration_hours': 0,
            'average_views': 0
        }
        
        total_views = 0
        
        for match in matches:
            # Tournament stats
            tournament = match.tournament or 'Unknown'
            stats['by_tournament'][tournament] = stats['by_tournament'].get(tournament, 0) + 1
            
            # Belt level stats
            belt = match.belt_level or 'Unknown'
            stats['by_belt_level'][belt] = stats['by_belt_level'].get(belt, 0) + 1
            
            # Division stats
            division = match.division or 'Unknown'
            stats['by_division'][division] = stats['by_division'].get(division, 0) + 1
            
            # Year stats
            year = match.year or 'Unknown'
            stats['by_year'][str(year)] = stats['by_year'].get(str(year), 0) + 1
            
            # Duration and views
            stats['total_duration_hours'] += match.duration / 3600
            total_views += match.view_count or 0
        
        stats['average_views'] = int(total_views / max(len(matches), 1))
        stats['total_duration_hours'] = round(stats['total_duration_hours'], 1)
        
        return stats

# Global scraper instance
ibjjf_scraper = YouTubeIBJJFScraper()