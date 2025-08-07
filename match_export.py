"""
Match Results Export System
Export match data to various formats (CSV, PDF, JSON, Excel)
"""

import csv
import json
import io
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging
import pandas as pd

# PDF generation
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

class MatchExporter:
    """
    Comprehensive match data export system
    Supports multiple formats and customizable reports
    """
    
    def __init__(self, export_dir: str = "exports"):
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Export templates
        self.export_templates = {
            'basic_match': {
                'fields': [
                    'match_id', 'tournament', 'division', 'weight_class', 
                    'fighter1_name', 'fighter2_name', 'start_time', 'end_time',
                    'winner', 'victory_type', 'fighter1_score', 'fighter2_score',
                    'fighter1_advantages', 'fighter2_advantages', 
                    'fighter1_penalties', 'fighter2_penalties'
                ],
                'description': 'Basic match information and final scores'
            },
            'detailed_match': {
                'fields': [
                    'match_id', 'tournament', 'division', 'weight_class', 'belt_level',
                    'fighter1_name', 'fighter1_team', 'fighter2_name', 'fighter2_team',
                    'referee_name', 'start_time', 'end_time', 'duration_minutes',
                    'winner', 'victory_type', 'final_score',
                    'total_events', 'scoring_events', 'penalty_events',
                    'match_notes', 'video_url'
                ],
                'description': 'Comprehensive match details including events'
            },
            'tournament_summary': {
                'fields': [
                    'tournament_name', 'date', 'location', 'total_matches',
                    'divisions', 'weight_classes', 'total_participants',
                    'average_match_duration', 'total_points_scored',
                    'most_active_division', 'submission_rate'
                ],
                'description': 'Tournament-level statistics and summaries'
            },
            'fighter_performance': {
                'fields': [
                    'fighter_name', 'team', 'division', 'weight_class',
                    'matches_fought', 'wins', 'losses', 'win_rate',
                    'points_scored', 'points_conceded', 'advantages_earned',
                    'penalties_received', 'submissions', 'average_match_time'
                ],
                'description': 'Individual fighter performance statistics'
            }
        }
        
        # PDF styles
        if PDF_AVAILABLE:
            self.pdf_styles = getSampleStyleSheet()
            self.pdf_styles.add(ParagraphStyle(
                name='CustomTitle',
                parent=self.pdf_styles['Heading1'],
                fontSize=16,
                spaceAfter=30
            ))
    
    def export_match_csv(self, matches: List[Dict], filename: str = None, 
                        template: str = 'basic_match') -> Dict:
        """
        Export matches to CSV format
        """
        
        if not filename:
            filename = f"matches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        export_path = self.export_dir / filename
        
        try:
            if template not in self.export_templates:
                raise ValueError(f"Unknown template: {template}")
            
            template_config = self.export_templates[template]
            fields = template_config['fields']
            
            with open(export_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                
                for match in matches:
                    # Process match data for export
                    export_row = self._prepare_match_for_export(match, template)
                    writer.writerow(export_row)
            
            file_size = export_path.stat().st_size
            
            self.logger.info(f"Exported {len(matches)} matches to CSV: {filename}")
            
            return {
                'success': True,
                'format': 'csv',
                'filename': filename,
                'filepath': str(export_path),
                'records_exported': len(matches),
                'file_size_bytes': file_size,
                'template_used': template
            }
            
        except Exception as e:
            self.logger.error(f"CSV export failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'format': 'csv'
            }
    
    def export_match_json(self, matches: List[Dict], filename: str = None,
                         include_events: bool = True, pretty_print: bool = True) -> Dict:
        """
        Export matches to JSON format
        """
        
        if not filename:
            filename = f"matches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_path = self.export_dir / filename
        
        try:
            export_data = {
                'export_info': {
                    'generated_at': datetime.now().isoformat(),
                    'total_matches': len(matches),
                    'includes_events': include_events,
                    'format_version': '1.0'
                },
                'matches': []
            }
            
            for match in matches:
                match_data = match.copy()
                
                # Add calculated fields
                match_data['duration_minutes'] = self._calculate_match_duration(match)
                match_data['total_points'] = (match.get('fighter1_score', 0) + 
                                            match.get('fighter2_score', 0))
                
                # Include match events if requested
                if include_events and 'events' in match:
                    match_data['events'] = match['events']
                elif include_events:
                    # Try to fetch events from database
                    match_data['events'] = self._get_match_events(match.get('match_id'))
                
                export_data['matches'].append(match_data)
            
            # Write JSON file
            with open(export_path, 'w', encoding='utf-8') as jsonfile:
                if pretty_print:
                    json.dump(export_data, jsonfile, indent=2, default=str, ensure_ascii=False)
                else:
                    json.dump(export_data, jsonfile, default=str, ensure_ascii=False)
            
            file_size = export_path.stat().st_size
            
            self.logger.info(f"Exported {len(matches)} matches to JSON: {filename}")
            
            return {
                'success': True,
                'format': 'json',
                'filename': filename,
                'filepath': str(export_path),
                'records_exported': len(matches),
                'file_size_bytes': file_size,
                'includes_events': include_events
            }
            
        except Exception as e:
            self.logger.error(f"JSON export failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'format': 'json'
            }
    
    def export_match_excel(self, matches: List[Dict], filename: str = None,
                          include_summary: bool = True) -> Dict:
        """
        Export matches to Excel format with multiple sheets
        """
        
        if not filename:
            filename = f"matches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        
        export_path = self.export_dir / filename
        
        try:
            # Create Excel writer
            with pd.ExcelWriter(export_path, engine='openpyxl') as writer:
                
                # Main matches sheet
                matches_df = pd.DataFrame(matches)
                
                # Clean and prepare data
                if not matches_df.empty:
                    # Convert timestamps
                    if 'start_time' in matches_df.columns:
                        matches_df['start_time'] = pd.to_datetime(matches_df['start_time'], errors='coerce')
                    if 'end_time' in matches_df.columns:
                        matches_df['end_time'] = pd.to_datetime(matches_df['end_time'], errors='coerce')
                    
                    # Add calculated columns
                    matches_df['duration_minutes'] = matches_df.apply(
                        lambda row: self._calculate_match_duration(row.to_dict()), axis=1
                    )
                    matches_df['total_points'] = (matches_df.get('fighter1_score', 0) + 
                                                matches_df.get('fighter2_score', 0))
                
                matches_df.to_excel(writer, sheet_name='Matches', index=False)
                
                # Summary sheet
                if include_summary and not matches_df.empty:
                    summary_data = self._generate_match_summary(matches)
                    summary_df = pd.DataFrame(list(summary_data.items()), 
                                           columns=['Metric', 'Value'])
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
                
                # Tournament breakdown (if tournament data available)
                if 'tournament' in matches_df.columns and not matches_df.empty:
                    tournament_stats = matches_df.groupby('tournament').agg({
                        'match_id': 'count',
                        'fighter1_score': 'sum',
                        'fighter2_score': 'sum',
                        'duration_minutes': 'mean'
                    }).round(2)
                    
                    tournament_stats.columns = ['Total Matches', 'Fighter 1 Points', 
                                              'Fighter 2 Points', 'Avg Duration (min)']
                    tournament_stats.to_excel(writer, sheet_name='Tournaments')
                
                # Division breakdown
                if 'division' in matches_df.columns and not matches_df.empty:
                    division_stats = matches_df.groupby('division').agg({
                        'match_id': 'count',
                        'duration_minutes': 'mean',
                        'total_points': 'mean'
                    }).round(2)
                    
                    division_stats.columns = ['Total Matches', 'Avg Duration (min)', 'Avg Total Points']
                    division_stats.to_excel(writer, sheet_name='Divisions')
            
            file_size = export_path.stat().st_size
            
            self.logger.info(f"Exported {len(matches)} matches to Excel: {filename}")
            
            return {
                'success': True,
                'format': 'excel',
                'filename': filename,
                'filepath': str(export_path),
                'records_exported': len(matches),
                'file_size_bytes': file_size,
                'includes_summary': include_summary
            }
            
        except Exception as e:
            self.logger.error(f"Excel export failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'format': 'excel'
            }
    
    def export_match_pdf(self, matches: List[Dict], filename: str = None,
                        include_details: bool = True) -> Dict:
        """
        Export matches to PDF format
        """
        
        if not PDF_AVAILABLE:
            return {
                'success': False,
                'error': 'PDF libraries not available. Install reportlab: pip install reportlab',
                'format': 'pdf'
            }
        
        if not filename:
            filename = f"matches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        export_path = self.export_dir / filename
        
        try:
            # Create PDF document
            doc = SimpleDocTemplate(str(export_path), pagesize=letter,
                                  rightMargin=72, leftMargin=72,
                                  topMargin=72, bottomMargin=18)
            
            story = []
            styles = self.pdf_styles
            
            # Title
            title = Paragraph("BJJ Match Results Report", styles['CustomTitle'])
            story.append(title)
            story.append(Spacer(1, 12))
            
            # Report info
            report_info = f"""
            <b>Report Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>
            <b>Total Matches:</b> {len(matches)}<br/>
            <b>Export Type:</b> {'Detailed' if include_details else 'Summary'}
            """
            story.append(Paragraph(report_info, styles['Normal']))
            story.append(Spacer(1, 20))
            
            if include_details:
                # Detailed match information
                for i, match in enumerate(matches, 1):
                    story.extend(self._create_pdf_match_section(match, i, styles))
                    if i < len(matches):
                        story.append(Spacer(1, 20))
            else:
                # Summary table
                table_data = [['#', 'Tournament', 'Fighter 1', 'Fighter 2', 'Winner', 'Score']]
                
                for i, match in enumerate(matches, 1):
                    row = [
                        str(i),
                        match.get('tournament', 'N/A')[:20],
                        match.get('fighter1_name', 'N/A')[:15],
                        match.get('fighter2_name', 'N/A')[:15],
                        match.get('winner', 'N/A'),
                        f"{match.get('fighter1_score', 0)}-{match.get('fighter2_score', 0)}"
                    ]
                    table_data.append(row)
                
                table = Table(table_data)
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                
                story.append(table)
            
            # Build PDF
            doc.build(story)
            
            file_size = export_path.stat().st_size
            
            self.logger.info(f"Exported {len(matches)} matches to PDF: {filename}")
            
            return {
                'success': True,
                'format': 'pdf',
                'filename': filename,
                'filepath': str(export_path),
                'records_exported': len(matches),
                'file_size_bytes': file_size,
                'includes_details': include_details
            }
            
        except Exception as e:
            self.logger.error(f"PDF export failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'format': 'pdf'
            }
    
    def export_tournament_report(self, tournament_data: Dict, filename: str = None,
                               format_type: str = 'pdf') -> Dict:
        """
        Export comprehensive tournament report
        """
        
        if not filename:
            filename = f"tournament_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{format_type}"
        
        try:
            if format_type == 'pdf':
                return self._export_tournament_pdf(tournament_data, filename)
            elif format_type == 'excel':
                return self._export_tournament_excel(tournament_data, filename)
            elif format_type == 'json':
                return self.export_match_json([tournament_data], filename)
            else:
                raise ValueError(f"Unsupported format: {format_type}")
                
        except Exception as e:
            self.logger.error(f"Tournament report export failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'format': format_type
            }
    
    def _prepare_match_for_export(self, match: Dict, template: str) -> Dict:
        """
        Prepare match data for export based on template
        """
        
        export_row = {}
        template_fields = self.export_templates[template]['fields']
        
        for field in template_fields:
            if field in match:
                export_row[field] = match[field]
            else:
                # Handle calculated/derived fields
                if field == 'duration_minutes':
                    export_row[field] = self._calculate_match_duration(match)
                elif field == 'final_score':
                    f1_score = match.get('fighter1_score', 0)
                    f2_score = match.get('fighter2_score', 0)
                    export_row[field] = f"{f1_score}-{f2_score}"
                elif field == 'total_events':
                    export_row[field] = len(match.get('events', []))
                elif field == 'scoring_events':
                    events = match.get('events', [])
                    export_row[field] = len([e for e in events if e.get('event_type') == 'score'])
                elif field == 'penalty_events':
                    events = match.get('events', [])
                    export_row[field] = len([e for e in events if e.get('event_type') == 'penalty'])
                else:
                    export_row[field] = None
        
        return export_row
    
    def _calculate_match_duration(self, match: Dict) -> Optional[float]:
        """
        Calculate match duration in minutes
        """
        
        try:
            if 'start_time' in match and 'end_time' in match:
                start_time = match['start_time']
                end_time = match['end_time']
                
                if start_time and end_time:
                    if isinstance(start_time, str):
                        start_time = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
                    if isinstance(end_time, str):
                        end_time = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
                    
                    duration = (end_time - start_time).total_seconds() / 60
                    return round(duration, 2)
        except Exception:
            pass
        
        return None
    
    def _get_match_events(self, match_id: str) -> List[Dict]:
        """
        Get match events from database
        """
        
        try:
            # Try to get events from database
            from database_sqlite import db
            
            if db.test_connection():
                events = db.get_match_events(match_id)
                return events or []
        except Exception:
            pass
        
        return []
    
    def _generate_match_summary(self, matches: List[Dict]) -> Dict:
        """
        Generate summary statistics from matches
        """
        
        if not matches:
            return {}
        
        summary = {
            'Total Matches': len(matches),
            'Tournaments': len(set(m.get('tournament') for m in matches if m.get('tournament'))),
            'Divisions': len(set(m.get('division') for m in matches if m.get('division'))),
            'Total Points Scored': sum(m.get('fighter1_score', 0) + m.get('fighter2_score', 0) for m in matches),
            'Average Points Per Match': 0,
            'Submissions': len([m for m in matches if m.get('victory_type') == 'submission']),
            'Decisions': len([m for m in matches if m.get('victory_type') == 'decision']),
            'Average Match Duration (min)': 0
        }
        
        # Calculate averages
        if matches:
            summary['Average Points Per Match'] = round(summary['Total Points Scored'] / len(matches), 2)
            
            durations = [self._calculate_match_duration(m) for m in matches]
            valid_durations = [d for d in durations if d is not None]
            if valid_durations:
                summary['Average Match Duration (min)'] = round(sum(valid_durations) / len(valid_durations), 2)
        
        return summary
    
    def _create_pdf_match_section(self, match: Dict, match_num: int, styles) -> List:
        """
        Create PDF section for individual match
        """
        
        elements = []
        
        # Match header
        header = f"Match {match_num}: {match.get('fighter1_name', 'Fighter 1')} vs {match.get('fighter2_name', 'Fighter 2')}"
        elements.append(Paragraph(header, styles['Heading2']))
        
        # Match details
        details = f"""
        <b>Tournament:</b> {match.get('tournament', 'N/A')}<br/>
        <b>Division:</b> {match.get('division', 'N/A')}<br/>
        <b>Weight Class:</b> {match.get('weight_class', 'N/A')}<br/>
        <b>Start Time:</b> {match.get('start_time', 'N/A')}<br/>
        <b>Duration:</b> {self._calculate_match_duration(match) or 'N/A'} minutes<br/>
        <b>Winner:</b> {match.get('winner', 'N/A')}<br/>
        <b>Victory Type:</b> {match.get('victory_type', 'N/A')}
        """
        elements.append(Paragraph(details, styles['Normal']))
        
        # Score table
        score_data = [
            ['', 'Points', 'Advantages', 'Penalties'],
            ['Fighter 1', str(match.get('fighter1_score', 0)), 
             str(match.get('fighter1_advantages', 0)), str(match.get('fighter1_penalties', 0))],
            ['Fighter 2', str(match.get('fighter2_score', 0)), 
             str(match.get('fighter2_advantages', 0)), str(match.get('fighter2_penalties', 0))]
        ]
        
        score_table = Table(score_data)
        score_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.white),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        elements.append(score_table)
        
        return elements
    
    def _export_tournament_pdf(self, tournament_data: Dict, filename: str) -> Dict:
        """
        Export tournament report to PDF
        """
        
        if not PDF_AVAILABLE:
            return {'success': False, 'error': 'PDF libraries not available'}
        
        export_path = self.export_dir / filename
        
        try:
            doc = SimpleDocTemplate(str(export_path), pagesize=A4)
            story = []
            styles = self.pdf_styles
            
            # Title
            title = Paragraph(f"Tournament Report: {tournament_data.get('name', 'Unknown')}", 
                            styles['CustomTitle'])
            story.append(title)
            story.append(Spacer(1, 20))
            
            # Tournament info
            info = f"""
            <b>Date:</b> {tournament_data.get('date', 'N/A')}<br/>
            <b>Location:</b> {tournament_data.get('location', 'N/A')}<br/>
            <b>Total Matches:</b> {tournament_data.get('total_matches', 0)}<br/>
            <b>Participants:</b> {tournament_data.get('total_participants', 0)}
            """
            story.append(Paragraph(info, styles['Normal']))
            story.append(Spacer(1, 20))
            
            # Statistics
            if 'statistics' in tournament_data:
                story.append(Paragraph("Tournament Statistics", styles['Heading2']))
                
                stats = tournament_data['statistics']
                stats_text = "<br/>".join([f"<b>{k}:</b> {v}" for k, v in stats.items()])
                story.append(Paragraph(stats_text, styles['Normal']))
            
            doc.build(story)
            
            return {
                'success': True,
                'format': 'pdf',
                'filename': filename,
                'filepath': str(export_path),
                'file_size_bytes': export_path.stat().st_size
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e), 'format': 'pdf'}
    
    def _export_tournament_excel(self, tournament_data: Dict, filename: str) -> Dict:
        """
        Export tournament report to Excel
        """
        
        export_path = self.export_dir / filename
        
        try:
            with pd.ExcelWriter(export_path, engine='openpyxl') as writer:
                
                # Tournament info sheet
                info_df = pd.DataFrame(list(tournament_data.items()), 
                                     columns=['Field', 'Value'])
                info_df.to_excel(writer, sheet_name='Tournament Info', index=False)
                
                # Matches sheet
                if 'matches' in tournament_data:
                    matches_df = pd.DataFrame(tournament_data['matches'])
                    matches_df.to_excel(writer, sheet_name='Matches', index=False)
                
                # Statistics sheet
                if 'statistics' in tournament_data:
                    stats_df = pd.DataFrame(list(tournament_data['statistics'].items()),
                                          columns=['Statistic', 'Value'])
                    stats_df.to_excel(writer, sheet_name='Statistics', index=False)
            
            return {
                'success': True,
                'format': 'excel',
                'filename': filename,
                'filepath': str(export_path),
                'file_size_bytes': export_path.stat().st_size
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e), 'format': 'excel'}
    
    def get_available_templates(self) -> Dict:
        """
        Get available export templates
        """
        
        return {
            'templates': self.export_templates,
            'formats': ['csv', 'json', 'excel', 'pdf'],
            'pdf_available': PDF_AVAILABLE
        }
    
    def list_exports(self) -> List[Dict]:
        """
        List all exported files
        """
        
        exports = []
        
        try:
            for file_path in self.export_dir.iterdir():
                if file_path.is_file():
                    stat = file_path.stat()
                    
                    export_info = {
                        'filename': file_path.name,
                        'format': file_path.suffix[1:],  # Remove dot
                        'size_bytes': stat.st_size,
                        'size_mb': round(stat.st_size / (1024 * 1024), 2),
                        'created_at': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                        'modified_at': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        'filepath': str(file_path)
                    }
                    
                    exports.append(export_info)
            
            # Sort by creation time (newest first)
            exports.sort(key=lambda x: x['created_at'], reverse=True)
            
        except Exception as e:
            self.logger.error(f"Failed to list exports: {e}")
        
        return exports

# Global match exporter
match_exporter = MatchExporter()