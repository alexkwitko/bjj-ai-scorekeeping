#!/usr/bin/env python3
"""
Analytics Dashboard System
Comprehensive analytics and reporting for BJJ AI Scorekeeping System
"""

import sqlite3
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import logging

class BJJAnalyticsDashboard:
    """Advanced analytics dashboard for BJJ AI system"""
    
    def __init__(self, db_path="recordings/matches.db"):
        self.db_path = db_path
        self.df_matches = None
        self.df_events = None
        self.df_scores = None
        self._load_data()
        
        # Configure plotting
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def _load_data(self):
        """Load data from database into DataFrames"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Load matches
                self.df_matches = pd.read_sql_query('''
                    SELECT * FROM matches WHERE duration > 0
                ''', conn)
                
                # Load events
                self.df_events = pd.read_sql_query('''
                    SELECT * FROM match_events
                ''', conn)
                
                # Load score changes
                self.df_scores = pd.read_sql_query('''
                    SELECT * FROM score_changes
                ''', conn)
                
                # Process data
                self._process_data()
                
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            # Initialize empty DataFrames
            self.df_matches = pd.DataFrame()
            self.df_events = pd.DataFrame()
            self.df_scores = pd.DataFrame()
    
    def _process_data(self):
        """Process and clean data"""
        try:
            if not self.df_matches.empty:
                # Convert dates
                self.df_matches['date'] = pd.to_datetime(self.df_matches['date'])
                self.df_matches['created_at'] = pd.to_datetime(self.df_matches['created_at'])
                
                # Parse final_score JSON
                self.df_matches['final_score_parsed'] = self.df_matches['final_score'].apply(
                    lambda x: json.loads(x) if x else {}
                )
                
                # Add derived columns
                self.df_matches['duration_minutes'] = self.df_matches['duration'] / 60
                self.df_matches['year'] = self.df_matches['date'].dt.year
                self.df_matches['month'] = self.df_matches['date'].dt.month
                self.df_matches['weekday'] = self.df_matches['date'].dt.dayofweek
                
            if not self.df_events.empty:
                # Parse event data JSON
                self.df_events['data_parsed'] = self.df_events['data'].apply(
                    lambda x: json.loads(x) if x else {}
                )
                
        except Exception as e:
            logging.error(f"Error processing data: {e}")
    
    def get_dashboard_summary(self) -> Dict:
        """Get high-level dashboard summary"""
        try:
            if self.df_matches.empty:
                return {
                    'total_matches': 0,
                    'total_duration_hours': 0,
                    'average_match_duration': 0,
                    'total_events': 0,
                    'total_score_changes': 0,
                    'unique_competitors': 0
                }
            
            # Basic statistics
            total_matches = len(self.df_matches)
            total_duration_hours = self.df_matches['duration'].sum() / 3600
            avg_duration = self.df_matches['duration_minutes'].mean()
            total_events = len(self.df_events)
            total_score_changes = len(self.df_scores)
            
            # Unique competitors
            competitors = set()
            for _, row in self.df_matches.iterrows():
                competitors.add(row['competitor1_name'])
                competitors.add(row['competitor2_name'])
            competitors.discard('')  # Remove empty names
            
            return {
                'total_matches': total_matches,
                'total_duration_hours': round(total_duration_hours, 1),
                'average_match_duration': round(avg_duration, 1),
                'total_events': total_events,
                'total_score_changes': total_score_changes,
                'unique_competitors': len(competitors),
                'matches_this_month': len(self.df_matches[
                    self.df_matches['date'] >= datetime.now() - timedelta(days=30)
                ]),
                'most_active_division': self._get_most_common_value('division'),
                'most_active_weight_class': self._get_most_common_value('weight_class'),
                'average_events_per_match': round(total_events / total_matches, 1) if total_matches > 0 else 0
            }
            
        except Exception as e:
            logging.error(f"Error getting dashboard summary: {e}")
            return {}
    
    def _get_most_common_value(self, column: str) -> str:
        """Get most common value in a column"""
        try:
            values = self.df_matches[column].value_counts()
            return values.index[0] if not values.empty else 'Unknown'
        except:
            return 'Unknown'
    
    def get_competition_analysis(self) -> Dict:
        """Analyze competition patterns and trends"""
        try:
            if self.df_matches.empty:
                return {}
            
            analysis = {}
            
            # Division analysis
            division_stats = self.df_matches.groupby('division').agg({
                'id': 'count',
                'duration_minutes': ['mean', 'std'],
                'winner': lambda x: x.value_counts().iloc[0] if len(x) > 0 else 'N/A'
            }).round(2)
            analysis['division_stats'] = division_stats.to_dict()
            
            # Weight class analysis
            weight_stats = self.df_matches.groupby('weight_class').agg({
                'id': 'count',
                'duration_minutes': 'mean'
            }).round(2)
            analysis['weight_class_stats'] = weight_stats.to_dict()
            
            # Belt level analysis
            belt_analysis = self._analyze_belt_levels()
            analysis['belt_analysis'] = belt_analysis
            
            # Team performance
            team_analysis = self._analyze_team_performance()
            analysis['team_analysis'] = team_analysis
            
            # Match outcomes
            outcomes = self.df_matches['finish_type'].value_counts().to_dict()
            analysis['finish_types'] = outcomes
            
            # Scoring patterns
            scoring_analysis = self._analyze_scoring_patterns()
            analysis['scoring_patterns'] = scoring_analysis
            
            return analysis
            
        except Exception as e:
            logging.error(f"Error in competition analysis: {e}")
            return {}
    
    def _analyze_belt_levels(self) -> Dict:
        """Analyze performance by belt level"""
        try:
            belt_data = []
            
            for _, row in self.df_matches.iterrows():
                if row['competitor1_belt'] and row['competitor2_belt']:
                    belt_data.append({
                        'belt1': row['competitor1_belt'],
                        'belt2': row['competitor2_belt'],
                        'winner': row['winner'],
                        'duration': row['duration_minutes']
                    })
            
            if not belt_data:
                return {}
            
            df_belts = pd.DataFrame(belt_data)
            
            # Belt distribution
            all_belts = list(df_belts['belt1']) + list(df_belts['belt2'])
            belt_distribution = Counter(all_belts)
            
            # Average match duration by belt
            belt_durations = defaultdict(list)
            for _, row in df_belts.iterrows():
                belt_durations[row['belt1']].append(row['duration'])
                belt_durations[row['belt2']].append(row['duration'])
            
            avg_durations = {
                belt: np.mean(durations) 
                for belt, durations in belt_durations.items()
            }
            
            return {
                'belt_distribution': dict(belt_distribution),
                'average_match_duration_by_belt': avg_durations
            }
            
        except Exception as e:
            logging.error(f"Error analyzing belt levels: {e}")
            return {}
    
    def _analyze_team_performance(self) -> Dict:
        """Analyze team performance metrics"""
        try:
            team_stats = defaultdict(lambda: {
                'matches': 0,
                'wins': 0,
                'total_duration': 0,
                'competitors': set()
            })
            
            for _, row in self.df_matches.iterrows():
                team1 = row['competitor1_team']
                team2 = row['competitor2_team']
                winner = row['winner']
                duration = row['duration_minutes']
                
                if team1:
                    team_stats[team1]['matches'] += 1
                    team_stats[team1]['total_duration'] += duration
                    team_stats[team1]['competitors'].add(row['competitor1_name'])
                    if winner == row['competitor1_name']:
                        team_stats[team1]['wins'] += 1
                
                if team2:
                    team_stats[team2]['matches'] += 1
                    team_stats[team2]['total_duration'] += duration
                    team_stats[team2]['competitors'].add(row['competitor2_name'])
                    if winner == row['competitor2_name']:
                        team_stats[team2]['wins'] += 1
            
            # Calculate win rates and other metrics
            team_analysis = {}
            for team, stats in team_stats.items():
                if stats['matches'] > 0:
                    team_analysis[team] = {
                        'matches': stats['matches'],
                        'wins': stats['wins'],
                        'win_rate': stats['wins'] / stats['matches'],
                        'avg_duration': stats['total_duration'] / stats['matches'],
                        'active_competitors': len(stats['competitors'])
                    }
            
            return team_analysis
            
        except Exception as e:
            logging.error(f"Error analyzing team performance: {e}")
            return {}
    
    def _analyze_scoring_patterns(self) -> Dict:
        """Analyze scoring patterns and techniques"""
        try:
            if self.df_scores.empty:
                return {}
            
            # Score type distribution
            score_types = self.df_scores['score_type'].value_counts().to_dict()
            
            # Points distribution
            points_dist = self.df_scores['points'].value_counts().to_dict()
            
            # Average scoring confidence by type
            confidence_by_type = self.df_scores.groupby('score_type')['referee_confidence'].mean().to_dict()
            
            # Scoring timeline analysis
            avg_score_timing = self.df_scores.groupby('score_type')['timestamp'].mean().to_dict()
            
            return {
                'score_type_distribution': score_types,
                'points_distribution': points_dist,
                'confidence_by_score_type': confidence_by_type,
                'average_score_timing': avg_score_timing
            }
            
        except Exception as e:
            logging.error(f"Error analyzing scoring patterns: {e}")
            return {}
    
    def get_performance_metrics(self) -> Dict:
        """Get AI system performance metrics"""
        try:
            if self.df_events.empty:
                return {}
            
            # Event type distribution
            event_types = self.df_events['event_type'].value_counts().to_dict()
            
            # Average confidence by event type (if available in data)
            confidence_data = []
            for _, row in self.df_events.iterrows():
                try:
                    data = json.loads(row['data']) if row['data'] else {}
                    if 'confidence' in data:
                        confidence_data.append({
                            'event_type': row['event_type'],
                            'confidence': data['confidence']
                        })
                except:
                    continue
            
            confidence_analysis = {}
            if confidence_data:
                df_conf = pd.DataFrame(confidence_data)
                confidence_analysis = df_conf.groupby('event_type')['confidence'].mean().to_dict()
            
            # System reliability metrics
            reliability_metrics = self._calculate_reliability_metrics()
            
            return {
                'event_type_distribution': event_types,
                'confidence_by_event_type': confidence_analysis,
                'reliability_metrics': reliability_metrics,
                'total_processing_time': self._calculate_total_processing_time()
            }
            
        except Exception as e:
            logging.error(f"Error getting performance metrics: {e}")
            return {}
    
    def _calculate_reliability_metrics(self) -> Dict:
        """Calculate system reliability metrics"""
        try:
            if self.df_events.empty:
                return {}
            
            # Count error events
            error_events = len(self.df_events[self.df_events['event_type'].str.contains('error', case=False, na=False)])
            total_events = len(self.df_events)
            
            # Calculate uptime (based on match duration vs errors)
            uptime_percentage = ((total_events - error_events) / total_events * 100) if total_events > 0 else 0
            
            return {
                'total_events': total_events,
                'error_events': error_events,
                'error_rate': error_events / total_events if total_events > 0 else 0,
                'uptime_percentage': uptime_percentage,
                'mean_time_between_failures': total_events / (error_events + 1)  # +1 to avoid division by zero
            }
            
        except Exception as e:
            logging.error(f"Error calculating reliability metrics: {e}")
            return {}
    
    def _calculate_total_processing_time(self) -> float:
        """Calculate total processing time"""
        try:
            total_time = 0.0
            
            for _, row in self.df_events.iterrows():
                try:
                    data = json.loads(row['data']) if row['data'] else {}
                    if 'processing_time' in data:
                        total_time += data['processing_time']
                except:
                    continue
            
            return total_time
            
        except Exception as e:
            logging.error(f"Error calculating processing time: {e}")
            return 0.0
    
    def generate_match_timeline_chart(self, match_id: str) -> str:
        """Generate timeline chart for a specific match"""
        try:
            # Get match events
            match_events = self.df_events[self.df_events['match_id'] == match_id].copy()
            match_scores = self.df_scores[self.df_scores['match_id'] == match_id].copy()
            
            if match_events.empty and match_scores.empty:
                return ""
            
            plt.figure(figsize=(12, 8))
            
            # Plot events
            if not match_events.empty:
                event_times = match_events['timestamp'].tolist()
                event_types = match_events['event_type'].tolist()
                
                # Create event timeline
                y_positions = range(len(event_types))
                plt.scatter(event_times, y_positions, alpha=0.7, s=100, c='blue')
                
                for i, (time, event) in enumerate(zip(event_times, event_types)):
                    plt.annotate(event, (time, i), xytext=(5, 0), textcoords='offset points')
            
            # Plot score changes
            if not match_scores.empty:
                score_times = match_scores['timestamp'].tolist()
                competitors = match_scores['competitor'].tolist()
                points = match_scores['points'].tolist()
                
                for i, (time, comp, pts) in enumerate(zip(score_times, competitors, points)):
                    y_pos = len(match_events) + i
                    plt.scatter(time, y_pos, alpha=0.8, s=150, c='red', marker='^')
                    plt.annotate(f'{comp}: +{pts}', (time, y_pos), xytext=(5, 0), textcoords='offset points')
            
            plt.xlabel('Time (seconds)')
            plt.ylabel('Events')
            plt.title(f'Match Timeline - {match_id}')
            plt.grid(True, alpha=0.3)
            
            # Convert to base64 string
            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=150)
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.getvalue()).decode()
            buffer.close()
            plt.close()
            
            return f"data:image/png;base64,{image_base64}"
            
        except Exception as e:
            logging.error(f"Error generating timeline chart: {e}")
            return ""
    
    def generate_statistics_charts(self) -> Dict[str, str]:
        """Generate various statistics charts"""
        try:
            charts = {}
            
            if not self.df_matches.empty:
                # Match duration distribution
                charts['duration_distribution'] = self._create_duration_distribution_chart()
                
                # Division pie chart
                charts['division_pie'] = self._create_division_pie_chart()
                
                # Monthly activity
                charts['monthly_activity'] = self._create_monthly_activity_chart()
                
                # Win rate by team
                charts['team_performance'] = self._create_team_performance_chart()
            
            if not self.df_scores.empty:
                # Scoring patterns
                charts['scoring_patterns'] = self._create_scoring_patterns_chart()
                
                # Score timeline
                charts['score_timeline'] = self._create_score_timeline_chart()
            
            return charts
            
        except Exception as e:
            logging.error(f"Error generating statistics charts: {e}")
            return {}
    
    def _create_duration_distribution_chart(self) -> str:
        """Create match duration distribution chart"""
        try:
            plt.figure(figsize=(10, 6))
            durations = self.df_matches['duration_minutes'].dropna()
            
            plt.hist(durations, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            plt.xlabel('Match Duration (minutes)')
            plt.ylabel('Number of Matches')
            plt.title('Match Duration Distribution')
            plt.grid(True, alpha=0.3)
            
            # Add statistics
            mean_duration = durations.mean()
            plt.axvline(mean_duration, color='red', linestyle='--', alpha=0.8, label=f'Mean: {mean_duration:.1f} min')
            plt.legend()
            
            return self._save_chart_as_base64()
            
        except Exception as e:
            logging.error(f"Error creating duration chart: {e}")
            return ""
    
    def _create_division_pie_chart(self) -> str:
        """Create division distribution pie chart"""
        try:
            plt.figure(figsize=(8, 8))
            division_counts = self.df_matches['division'].value_counts()
            
            plt.pie(division_counts.values, labels=division_counts.index, autopct='%1.1f%%', startangle=90)
            plt.title('Match Distribution by Division')
            
            return self._save_chart_as_base64()
            
        except Exception as e:
            logging.error(f"Error creating division pie chart: {e}")
            return ""
    
    def _create_monthly_activity_chart(self) -> str:
        """Create monthly activity chart"""
        try:
            plt.figure(figsize=(12, 6))
            
            # Group by month
            monthly_counts = self.df_matches.groupby(self.df_matches['date'].dt.to_period('M')).size()
            
            x_pos = range(len(monthly_counts))
            plt.bar(x_pos, monthly_counts.values, alpha=0.7, color='lightgreen')
            plt.xlabel('Month')
            plt.ylabel('Number of Matches')
            plt.title('Monthly Match Activity')
            plt.xticks(x_pos, [str(period) for period in monthly_counts.index], rotation=45)
            plt.grid(True, alpha=0.3)
            
            return self._save_chart_as_base64()
            
        except Exception as e:
            logging.error(f"Error creating monthly activity chart: {e}")
            return ""
    
    def _create_team_performance_chart(self) -> str:
        """Create team performance chart"""
        try:
            team_analysis = self._analyze_team_performance()
            
            if not team_analysis:
                return ""
            
            plt.figure(figsize=(12, 8))
            
            teams = list(team_analysis.keys())[:10]  # Top 10 teams
            win_rates = [team_analysis[team]['win_rate'] for team in teams]
            match_counts = [team_analysis[team]['matches'] for team in teams]
            
            # Create bubble chart
            plt.scatter(win_rates, teams, s=[count*10 for count in match_counts], alpha=0.6)
            plt.xlabel('Win Rate')
            plt.ylabel('Team')
            plt.title('Team Performance (Bubble size = Number of matches)')
            plt.grid(True, alpha=0.3)
            
            return self._save_chart_as_base64()
            
        except Exception as e:
            logging.error(f"Error creating team performance chart: {e}")
            return ""
    
    def _create_scoring_patterns_chart(self) -> str:
        """Create scoring patterns chart"""
        try:
            plt.figure(figsize=(10, 6))
            
            score_types = self.df_scores['score_type'].value_counts()
            
            plt.bar(range(len(score_types)), score_types.values, alpha=0.7, color='orange')
            plt.xlabel('Score Type')
            plt.ylabel('Frequency')
            plt.title('Scoring Technique Distribution')
            plt.xticks(range(len(score_types)), score_types.index, rotation=45)
            plt.grid(True, alpha=0.3)
            
            return self._save_chart_as_base64()
            
        except Exception as e:
            logging.error(f"Error creating scoring patterns chart: {e}")
            return ""
    
    def _create_score_timeline_chart(self) -> str:
        """Create score timeline chart"""
        try:
            plt.figure(figsize=(12, 6))
            
            # Plot scoring events over time
            timestamps = self.df_scores['timestamp']
            points = self.df_scores['points']
            
            plt.scatter(timestamps, points, alpha=0.6, color='purple')
            plt.xlabel('Match Time (seconds)')
            plt.ylabel('Points Scored')
            plt.title('Scoring Timeline Across All Matches')
            plt.grid(True, alpha=0.3)
            
            return self._save_chart_as_base64()
            
        except Exception as e:
            logging.error(f"Error creating score timeline chart: {e}")
            return ""
    
    def _save_chart_as_base64(self) -> str:
        """Save current matplotlib chart as base64 string"""
        try:
            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=150)
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.getvalue()).decode()
            buffer.close()
            plt.close()
            
            return f"data:image/png;base64,{image_base64}"
            
        except Exception as e:
            logging.error(f"Error saving chart: {e}")
            return ""
    
    def export_analytics_report(self, filepath: str) -> bool:
        """Export comprehensive analytics report"""
        try:
            report = {
                'generated_at': datetime.now().isoformat(),
                'summary': self.get_dashboard_summary(),
                'competition_analysis': self.get_competition_analysis(),
                'performance_metrics': self.get_performance_metrics(),
                'data_statistics': {
                    'matches_analyzed': len(self.df_matches),
                    'events_analyzed': len(self.df_events),
                    'scores_analyzed': len(self.df_scores)
                }
            }
            
            with open(filepath, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            print(f"✅ Analytics report exported to {filepath}")
            return True
            
        except Exception as e:
            logging.error(f"Error exporting analytics report: {e}")
            return False


def main():
    """Test analytics dashboard"""
    dashboard = BJJAnalyticsDashboard()
    
    # Get summary
    summary = dashboard.get_dashboard_summary()
    print("📊 Dashboard Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # Get competition analysis
    competition_analysis = dashboard.get_competition_analysis()
    print(f"\n🏆 Competition Analysis: {len(competition_analysis)} categories analyzed")
    
    # Get performance metrics
    performance = dashboard.get_performance_metrics()
    print(f"\n⚡ Performance Metrics: {len(performance)} categories analyzed")
    
    # Generate charts
    charts = dashboard.generate_statistics_charts()
    print(f"\n📈 Generated {len(charts)} statistical charts")
    
    # Export report
    report_path = "analytics_report.json"
    if dashboard.export_analytics_report(report_path):
        print(f"✅ Full analytics report saved to {report_path}")

if __name__ == "__main__":
    main()