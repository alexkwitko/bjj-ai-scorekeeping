#!/usr/bin/env python3
"""
Submission Success Statistics Calculator
Calculates and tracks comprehensive submission success metrics and analytics
"""

import time
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque
import json
import logging
from datetime import datetime, timedelta
import numpy as np
import statistics

class StatisticType(Enum):
    SUCCESS_RATE = "success_rate"
    AVERAGE_DURATION = "average_duration"
    ATTEMPT_FREQUENCY = "attempt_frequency"
    PHASE_BREAKDOWN = "phase_breakdown"
    ESCAPE_RATE = "escape_rate"
    COUNTER_EFFECTIVENESS = "counter_effectiveness"

class ComparisonMetric(Enum):
    BY_TECHNIQUE = "by_technique"
    BY_FIGHTER = "by_fighter"
    BY_POSITION = "by_position"
    BY_BELT_LEVEL = "by_belt_level"
    BY_TIME_PERIOD = "by_time_period"

@dataclass
class SubmissionRecord:
    submission_id: str
    technique_name: str
    fighter_id: str
    opponent_id: str
    timestamp: float
    duration: float
    success: bool
    position: Optional[str] = None
    belt_level: Optional[str] = None
    setup_phase_duration: float = 0.0
    finish_phase_duration: float = 0.0
    escape_attempts: int = 0
    pressure_applications: int = 0
    completion_method: Optional[str] = None  # tap, verbal_tap, referee_stoppage
    additional_data: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TechniqueStatistics:
    technique_name: str
    total_attempts: int = 0
    successful_attempts: int = 0
    failed_attempts: int = 0
    success_rate: float = 0.0
    average_duration: float = 0.0
    median_duration: float = 0.0
    fastest_success: float = float('inf')
    slowest_success: float = 0.0
    average_setup_time: float = 0.0
    average_finish_time: float = 0.0
    common_escape_points: List[str] = field(default_factory=list)
    success_by_position: Dict[str, float] = field(default_factory=dict)
    success_by_belt_level: Dict[str, float] = field(default_factory=dict)
    monthly_trend: List[Tuple[str, float]] = field(default_factory=list)

@dataclass
class FighterStatistics:
    fighter_id: str
    submission_attempts: int = 0
    successful_submissions: int = 0
    submission_success_rate: float = 0.0
    times_submitted: int = 0
    submission_defense_rate: float = 0.0
    favorite_techniques: List[Tuple[str, int]] = field(default_factory=list)
    vulnerable_to_techniques: List[Tuple[str, int]] = field(default_factory=list)
    average_submission_time: float = 0.0
    best_positions_for_submissions: List[Tuple[str, float]] = field(default_factory=list)
    escape_success_rate: float = 0.0

@dataclass
class ComparisonAnalysis:
    metric_type: ComparisonMetric
    data_points: List[Dict[str, Any]]
    insights: List[str]
    recommendations: List[str]
    statistical_significance: float

class SubmissionStatisticsCalculator:
    """Advanced submission statistics and success rate calculator"""
    
    def __init__(self):
        # Data storage
        self.submission_records = deque(maxlen=10000)  # Store last 10k submissions
        self.technique_stats = {}  # technique_name -> TechniqueStatistics
        self.fighter_stats = {}   # fighter_id -> FighterStatistics
        
        # Real-time calculation cache
        self.stats_cache = {}
        self.cache_expiry = {}
        self.cache_ttl = 300  # 5 minutes
        
        # Analysis parameters
        self.minimum_sample_size = 5  # Minimum attempts for reliable statistics
        self.confidence_threshold = 0.95
        
        # Threading for background calculations
        self.calculation_lock = threading.RLock()
        self.background_thread = None
        self.running = False
        
        self.logger = logging.getLogger(__name__)
    
    def record_submission_attempt(self, submission_data: Dict[str, Any]) -> bool:
        """Record a submission attempt for statistical analysis"""
        try:
            with self.calculation_lock:
                # Create submission record
                record = SubmissionRecord(
                    submission_id=submission_data.get('submission_id', ''),
                    technique_name=submission_data.get('technique_name', 'unknown'),
                    fighter_id=submission_data.get('fighter_id', ''),
                    opponent_id=submission_data.get('opponent_id', ''),
                    timestamp=submission_data.get('timestamp', time.time()),
                    duration=submission_data.get('duration', 0.0),
                    success=submission_data.get('success', False),
                    position=submission_data.get('position'),
                    belt_level=submission_data.get('belt_level'),
                    setup_phase_duration=submission_data.get('setup_phase_duration', 0.0),
                    finish_phase_duration=submission_data.get('finish_phase_duration', 0.0),
                    escape_attempts=submission_data.get('escape_attempts', 0),
                    pressure_applications=submission_data.get('pressure_applications', 0),
                    completion_method=submission_data.get('completion_method'),
                    additional_data=submission_data.get('additional_data', {})
                )
                
                # Store record
                self.submission_records.append(record)
                
                # Update statistics
                self._update_technique_statistics(record)
                self._update_fighter_statistics(record)
                
                # Clear relevant cache entries
                self._invalidate_cache(record.technique_name, record.fighter_id)
                
                self.logger.debug(f"Recorded submission attempt: {record.submission_id}")
                return True
                
        except Exception as e:
            self.logger.error(f"Error recording submission attempt: {e}")
            return False
    
    def calculate_technique_success_rate(self, technique_name: str, filters: Dict[str, Any] = None) -> Dict[str, Any]:
        """Calculate success rate for a specific technique"""
        cache_key = f"technique_success_{technique_name}_{hash(str(filters))}"
        
        # Check cache
        if self._is_cache_valid(cache_key):
            return self.stats_cache[cache_key]
        
        with self.calculation_lock:
            # Filter records
            records = self._filter_records(
                technique_name=technique_name,
                filters=filters
            )
            
            if not records:
                return {'error': 'No records found for technique'}
            
            # Calculate statistics
            total_attempts = len(records)
            successful_attempts = len([r for r in records if r.success])
            success_rate = (successful_attempts / total_attempts) * 100
            
            # Duration statistics
            successful_durations = [r.duration for r in records if r.success and r.duration > 0]
            failed_durations = [r.duration for r in records if not r.success and r.duration > 0]
            
            stats = {
                'technique_name': technique_name,
                'total_attempts': total_attempts,
                'successful_attempts': successful_attempts,
                'failed_attempts': total_attempts - successful_attempts,
                'success_rate': success_rate,
                'sample_size_sufficient': total_attempts >= self.minimum_sample_size,
                'confidence_level': self._calculate_confidence_level(successful_attempts, total_attempts)
            }
            
            # Duration analysis
            if successful_durations:
                stats['successful_duration'] = {
                    'average': statistics.mean(successful_durations),
                    'median': statistics.median(successful_durations),
                    'fastest': min(successful_durations),
                    'slowest': max(successful_durations),
                    'standard_deviation': statistics.stdev(successful_durations) if len(successful_durations) > 1 else 0
                }
            
            if failed_durations:
                stats['failed_duration'] = {
                    'average': statistics.mean(failed_durations),
                    'median': statistics.median(failed_durations),
                    'shortest': min(failed_durations),
                    'longest': max(failed_durations)
                }
            
            # Position analysis
            position_success = defaultdict(lambda: {'attempts': 0, 'successes': 0})
            for record in records:
                if record.position:
                    position_success[record.position]['attempts'] += 1
                    if record.success:
                        position_success[record.position]['successes'] += 1
            
            stats['success_by_position'] = {}
            for position, data in position_success.items():
                if data['attempts'] > 0:
                    stats['success_by_position'][position] = {
                        'success_rate': (data['successes'] / data['attempts']) * 100,
                        'attempts': data['attempts'],
                        'successes': data['successes']
                    }
            
            # Escape analysis
            escape_stats = self._analyze_escape_patterns(records)
            stats['escape_analysis'] = escape_stats
            
            # Time-based analysis
            time_analysis = self._analyze_time_patterns(records)
            stats['time_patterns'] = time_analysis
            
            # Cache result
            self._cache_result(cache_key, stats)
            
            return stats
    
    def calculate_fighter_submission_stats(self, fighter_id: str, as_attacker: bool = True) -> Dict[str, Any]:
        """Calculate submission statistics for a specific fighter"""
        cache_key = f"fighter_stats_{fighter_id}_{as_attacker}"
        
        if self._is_cache_valid(cache_key):
            return self.stats_cache[cache_key]
        
        with self.calculation_lock:
            if as_attacker:
                records = [r for r in self.submission_records if r.fighter_id == fighter_id]
            else:
                records = [r for r in self.submission_records if r.opponent_id == fighter_id]
            
            if not records:
                return {'error': 'No records found for fighter'}
            
            stats = {
                'fighter_id': fighter_id,
                'role': 'attacker' if as_attacker else 'defender',
                'total_submissions': len(records),
                'successful_submissions': len([r for r in records if r.success]),
                'success_rate': (len([r for r in records if r.success]) / len(records)) * 100
            }
            
            # Technique breakdown
            technique_stats = defaultdict(lambda: {'attempts': 0, 'successes': 0})
            for record in records:
                technique_stats[record.technique_name]['attempts'] += 1
                if record.success:
                    technique_stats[record.technique_name]['successes'] += 1
            
            stats['technique_breakdown'] = {}
            for technique, data in technique_stats.items():
                stats['technique_breakdown'][technique] = {
                    'attempts': data['attempts'],
                    'successes': data['successes'],
                    'success_rate': (data['successes'] / data['attempts']) * 100
                }
            
            # Find favorite techniques (most successful)
            favorite_techniques = []
            for technique, data in technique_stats.items():
                if data['attempts'] >= 3:  # Minimum attempts
                    success_rate = (data['successes'] / data['attempts']) * 100
                    favorite_techniques.append((technique, success_rate, data['attempts']))
            
            favorite_techniques.sort(key=lambda x: x[1], reverse=True)
            stats['favorite_techniques'] = favorite_techniques[:5]
            
            # Duration analysis
            durations = [r.duration for r in records if r.duration > 0]
            if durations:
                stats['duration_analysis'] = {
                    'average_time': statistics.mean(durations),
                    'median_time': statistics.median(durations),
                    'fastest_submission': min(durations),
                    'slowest_submission': max(durations)
                }
            
            # Performance trends
            monthly_performance = self._calculate_monthly_performance(records)
            stats['monthly_trends'] = monthly_performance
            
            self._cache_result(cache_key, stats)
            return stats
    
    def compare_techniques(self, technique_names: List[str], metric: StatisticType) -> ComparisonAnalysis:
        """Compare multiple techniques across different metrics"""
        with self.calculation_lock:
            data_points = []
            insights = []
            recommendations = []
            
            for technique in technique_names:
                records = [r for r in self.submission_records if r.technique_name == technique]
                
                if not records:
                    continue
                
                point = {'technique_name': technique}
                
                if metric == StatisticType.SUCCESS_RATE:
                    success_rate = (len([r for r in records if r.success]) / len(records)) * 100
                    point['value'] = success_rate
                    point['sample_size'] = len(records)
                    
                elif metric == StatisticType.AVERAGE_DURATION:
                    successful_durations = [r.duration for r in records if r.success and r.duration > 0]
                    if successful_durations:
                        point['value'] = statistics.mean(successful_durations)
                        point['sample_size'] = len(successful_durations)
                    
                elif metric == StatisticType.ATTEMPT_FREQUENCY:
                    point['value'] = len(records)
                    point['sample_size'] = len(records)
                
                data_points.append(point)
            
            # Sort by value
            data_points.sort(key=lambda x: x.get('value', 0), reverse=True)
            
            # Generate insights
            if data_points:
                best_technique = data_points[0]
                worst_technique = data_points[-1]
                
                if metric == StatisticType.SUCCESS_RATE:
                    insights.append(f"{best_technique['technique_name']} has the highest success rate at {best_technique['value']:.1f}%")
                    insights.append(f"{worst_technique['technique_name']} has the lowest success rate at {worst_technique['value']:.1f}%")
                    
                    # Recommendations
                    if best_technique['value'] > 70:
                        recommendations.append(f"Focus training on {best_technique['technique_name']} - high success rate technique")
                    if worst_technique['value'] < 30:
                        recommendations.append(f"Review {worst_technique['technique_name']} technique - low success rate may indicate technical issues")
            
            # Calculate statistical significance
            significance = self._calculate_statistical_significance(data_points)
            
            return ComparisonAnalysis(
                metric_type=ComparisonMetric.BY_TECHNIQUE,
                data_points=data_points,
                insights=insights,
                recommendations=recommendations,
                statistical_significance=significance
            )
    
    def generate_success_trends(self, time_period_days: int = 30, technique_name: str = None) -> Dict[str, Any]:
        """Generate success rate trends over time"""
        with self.calculation_lock:
            cutoff_time = time.time() - (time_period_days * 24 * 60 * 60)
            
            if technique_name:
                records = [r for r in self.submission_records 
                          if r.timestamp >= cutoff_time and r.technique_name == technique_name]
            else:
                records = [r for r in self.submission_records if r.timestamp >= cutoff_time]
            
            if not records:
                return {'error': 'No records found for time period'}
            
            # Group by day
            daily_stats = defaultdict(lambda: {'attempts': 0, 'successes': 0})
            
            for record in records:
                day_key = datetime.fromtimestamp(record.timestamp).strftime('%Y-%m-%d')
                daily_stats[day_key]['attempts'] += 1
                if record.success:
                    daily_stats[day_key]['successes'] += 1
            
            # Calculate daily success rates
            trend_data = []
            for day, stats in sorted(daily_stats.items()):
                success_rate = (stats['successes'] / stats['attempts']) * 100 if stats['attempts'] > 0 else 0
                trend_data.append({
                    'date': day,
                    'success_rate': success_rate,
                    'attempts': stats['attempts'],
                    'successes': stats['successes']
                })
            
            # Calculate trend direction
            if len(trend_data) >= 2:
                recent_avg = statistics.mean([d['success_rate'] for d in trend_data[-7:]])  # Last week
                earlier_avg = statistics.mean([d['success_rate'] for d in trend_data[:-7]])  # Earlier
                trend_direction = 'improving' if recent_avg > earlier_avg else 'declining'
            else:
                trend_direction = 'insufficient_data'
            
            return {
                'time_period_days': time_period_days,
                'technique_name': technique_name,
                'trend_data': trend_data,
                'trend_direction': trend_direction,
                'overall_success_rate': (sum(d['successes'] for d in trend_data) / 
                                       sum(d['attempts'] for d in trend_data)) * 100,
                'total_attempts': sum(d['attempts'] for d in trend_data),
                'total_successes': sum(d['successes'] for d in trend_data)
            }
    
    def _filter_records(self, technique_name: str = None, filters: Dict[str, Any] = None) -> List[SubmissionRecord]:
        """Filter submission records based on criteria"""
        records = list(self.submission_records)
        
        if technique_name:
            records = [r for r in records if r.technique_name == technique_name]
        
        if filters:
            if 'position' in filters:
                records = [r for r in records if r.position == filters['position']]
            
            if 'belt_level' in filters:
                records = [r for r in records if r.belt_level == filters['belt_level']]
            
            if 'fighter_id' in filters:
                records = [r for r in records if r.fighter_id == filters['fighter_id']]
            
            if 'time_range' in filters:
                start_time, end_time = filters['time_range']
                records = [r for r in records if start_time <= r.timestamp <= end_time]
            
            if 'min_duration' in filters:
                records = [r for r in records if r.duration >= filters['min_duration']]
        
        return records
    
    def _update_technique_statistics(self, record: SubmissionRecord):
        """Update technique-specific statistics"""
        technique = record.technique_name
        
        if technique not in self.technique_stats:
            self.technique_stats[technique] = TechniqueStatistics(technique_name=technique)
        
        stats = self.technique_stats[technique]
        stats.total_attempts += 1
        
        if record.success:
            stats.successful_attempts += 1
            if record.duration > 0:
                if record.duration < stats.fastest_success:
                    stats.fastest_success = record.duration
                if record.duration > stats.slowest_success:
                    stats.slowest_success = record.duration
        else:
            stats.failed_attempts += 1
        
        # Recalculate success rate
        stats.success_rate = (stats.successful_attempts / stats.total_attempts) * 100
        
        # Update duration averages
        all_durations = [r.duration for r in self.submission_records 
                        if r.technique_name == technique and r.duration > 0]
        if all_durations:
            stats.average_duration = statistics.mean(all_durations)
            stats.median_duration = statistics.median(all_durations)
    
    def _update_fighter_statistics(self, record: SubmissionRecord):
        """Update fighter-specific statistics"""
        fighter = record.fighter_id
        
        if fighter not in self.fighter_stats:
            self.fighter_stats[fighter] = FighterStatistics(fighter_id=fighter)
        
        stats = self.fighter_stats[fighter]
        stats.submission_attempts += 1
        
        if record.success:
            stats.successful_submissions += 1
        
        stats.submission_success_rate = (stats.successful_submissions / stats.submission_attempts) * 100
    
    def _analyze_escape_patterns(self, records: List[SubmissionRecord]) -> Dict[str, Any]:
        """Analyze escape patterns from submission records"""
        failed_records = [r for r in records if not r.success]
        
        if not failed_records:
            return {'escape_rate': 0, 'common_escape_points': []}
        
        escape_rate = (len(failed_records) / len(records)) * 100
        
        # Analyze when escapes typically occur
        escape_durations = [r.duration for r in failed_records if r.duration > 0]
        escape_points = []
        
        if escape_durations:
            early_escapes = len([d for d in escape_durations if d < 5.0])  # < 5 seconds
            mid_escapes = len([d for d in escape_durations if 5.0 <= d < 15.0])  # 5-15 seconds
            late_escapes = len([d for d in escape_durations if d >= 15.0])  # > 15 seconds
            
            total_escapes = len(escape_durations)
            
            escape_points = [
                {'phase': 'early', 'count': early_escapes, 'percentage': (early_escapes/total_escapes)*100},
                {'phase': 'mid', 'count': mid_escapes, 'percentage': (mid_escapes/total_escapes)*100},
                {'phase': 'late', 'count': late_escapes, 'percentage': (late_escapes/total_escapes)*100}
            ]
        
        return {
            'escape_rate': escape_rate,
            'total_escapes': len(failed_records),
            'escape_timing_distribution': escape_points,
            'average_escape_time': statistics.mean(escape_durations) if escape_durations else 0
        }
    
    def _analyze_time_patterns(self, records: List[SubmissionRecord]) -> Dict[str, Any]:
        """Analyze time-based patterns in submissions"""
        if not records:
            return {}
        
        # Setup vs finish time analysis
        setup_times = [r.setup_phase_duration for r in records if r.setup_phase_duration > 0]
        finish_times = [r.finish_phase_duration for r in records if r.finish_phase_duration > 0]
        
        patterns = {}
        
        if setup_times:
            patterns['setup_phase'] = {
                'average': statistics.mean(setup_times),
                'median': statistics.median(setup_times),
                'fastest': min(setup_times),
                'slowest': max(setup_times)
            }
        
        if finish_times:
            patterns['finish_phase'] = {
                'average': statistics.mean(finish_times),
                'median': statistics.median(finish_times),
                'fastest': min(finish_times),
                'slowest': max(finish_times)
            }
        
        # Pressure application analysis
        pressure_counts = [r.pressure_applications for r in records if r.pressure_applications > 0]
        if pressure_counts:
            patterns['pressure_applications'] = {
                'average': statistics.mean(pressure_counts),
                'most_pressure_applications': max(pressure_counts),
                'correlation_with_success': self._calculate_pressure_correlation(records)
            }
        
        return patterns
    
    def _calculate_pressure_correlation(self, records: List[SubmissionRecord]) -> float:
        """Calculate correlation between pressure applications and success"""
        if len(records) < 5:
            return 0.0
        
        try:
            pressure_counts = [r.pressure_applications for r in records]
            success_values = [1 if r.success else 0 for r in records]
            
            correlation = np.corrcoef(pressure_counts, success_values)[0, 1]
            return correlation if not np.isnan(correlation) else 0.0
        except:
            return 0.0
    
    def _calculate_monthly_performance(self, records: List[SubmissionRecord]) -> List[Dict[str, Any]]:
        """Calculate monthly performance trends"""
        monthly_stats = defaultdict(lambda: {'attempts': 0, 'successes': 0})
        
        for record in records:
            month_key = datetime.fromtimestamp(record.timestamp).strftime('%Y-%m')
            monthly_stats[month_key]['attempts'] += 1
            if record.success:
                monthly_stats[month_key]['successes'] += 1
        
        trends = []
        for month, stats in sorted(monthly_stats.items()):
            success_rate = (stats['successes'] / stats['attempts']) * 100 if stats['attempts'] > 0 else 0
            trends.append({
                'month': month,
                'attempts': stats['attempts'],
                'successes': stats['successes'],
                'success_rate': success_rate
            })
        
        return trends
    
    def _calculate_confidence_level(self, successes: int, total: int) -> float:
        """Calculate confidence level for success rate"""
        if total < self.minimum_sample_size:
            return 0.0
        
        # Simplified confidence calculation based on sample size
        confidence = min(0.95, 0.5 + (total / 100.0) * 0.45)
        return confidence
    
    def _calculate_statistical_significance(self, data_points: List[Dict[str, Any]]) -> float:
        """Calculate statistical significance of comparisons"""
        if len(data_points) < 2:
            return 0.0
        
        # Simplified significance based on sample sizes
        min_sample_size = min(point.get('sample_size', 0) for point in data_points)
        
        if min_sample_size < self.minimum_sample_size:
            return 0.3  # Low significance
        elif min_sample_size < 20:
            return 0.7  # Moderate significance
        else:
            return 0.95  # High significance
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cached result is still valid"""
        return (cache_key in self.stats_cache and 
                cache_key in self.cache_expiry and
                time.time() < self.cache_expiry[cache_key])
    
    def _cache_result(self, cache_key: str, result: Any):
        """Cache calculation result"""
        self.stats_cache[cache_key] = result
        self.cache_expiry[cache_key] = time.time() + self.cache_ttl
    
    def _invalidate_cache(self, technique_name: str = None, fighter_id: str = None):
        """Invalidate relevant cache entries"""
        keys_to_remove = []
        
        for key in self.stats_cache.keys():
            if technique_name and technique_name in key:
                keys_to_remove.append(key)
            elif fighter_id and fighter_id in key:
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            if key in self.stats_cache:
                del self.stats_cache[key]
            if key in self.cache_expiry:
                del self.cache_expiry[key]
    
    def get_overall_statistics(self) -> Dict[str, Any]:
        """Get overall submission statistics summary"""
        with self.calculation_lock:
            total_records = len(self.submission_records)
            successful_records = len([r for r in self.submission_records if r.success])
            
            if total_records == 0:
                return {'error': 'No submission records available'}
            
            overall_success_rate = (successful_records / total_records) * 100
            
            # Top techniques by success rate
            technique_success_rates = []
            for technique, stats in self.technique_stats.items():
                if stats.total_attempts >= self.minimum_sample_size:
                    technique_success_rates.append((technique, stats.success_rate, stats.total_attempts))
            
            technique_success_rates.sort(key=lambda x: x[1], reverse=True)
            
            # Recent trends
            recent_cutoff = time.time() - (7 * 24 * 60 * 60)  # Last 7 days
            recent_records = [r for r in self.submission_records if r.timestamp >= recent_cutoff]
            recent_success_rate = (len([r for r in recent_records if r.success]) / len(recent_records) * 100) if recent_records else 0
            
            return {
                'total_submissions': total_records,
                'successful_submissions': successful_records,
                'overall_success_rate': overall_success_rate,
                'techniques_tracked': len(self.technique_stats),
                'fighters_tracked': len(self.fighter_stats),
                'recent_success_rate': recent_success_rate,
                'top_techniques': technique_success_rates[:10],
                'cache_size': len(self.stats_cache)
            }

# Global statistics calculator instance
stats_calculator = SubmissionStatisticsCalculator()

def initialize_submission_statistics() -> SubmissionStatisticsCalculator:
    """Initialize the submission statistics system"""
    global stats_calculator
    stats_calculator = SubmissionStatisticsCalculator()
    return stats_calculator