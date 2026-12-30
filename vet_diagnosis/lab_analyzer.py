"""
Lab Results Analysis Module
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LabAnalyzer:
    """
    Analyze veterinary lab results
    """

    def __init__(self):
        """Initialize lab analyzer"""
        self.reference_ranges = {
            'WBC': {'min': 4.0, 'max': 15.0, 'unit': '10^3/μL'},
            'RBC': {'min': 5.5, 'max': 8.5, 'unit': '10^6/μL'},
            'Hemoglobin': {'min': 12.0, 'max': 18.0, 'unit': 'g/dL'},
            'Platelets': {'min': 200, 'max': 500, 'unit': '10^3/μL'},
            'Glucose': {'min': 70, 'max': 150, 'unit': 'mg/dL'},
            'Creatinine': {'min': 0.5, 'max': 1.8, 'unit': 'mg/dL'},
            'ALT': {'min': 10, 'max': 100, 'unit': 'U/L'},
            'AST': {'min': 10, 'max': 50, 'unit': 'U/L'},
        }

    def analyze_results(self, lab_results: Dict[str, float]) -> Dict:
        """
        Analyze lab results

        Args:
            lab_results: Dictionary of test names and values

        Returns:
            Analysis with flags and recommendations
        """
        analysis = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'results': {},
            'abnormal_values': [],
            'critical_values': [],
            'summary': '',
            'recommendations': []
        }

        for test, value in lab_results.items():
            if test not in self.reference_ranges:
                continue

            ref_range = self.reference_ranges[test]
            is_normal = ref_range['min'] <= value <= ref_range['max']

            status = 'normal'
            if not is_normal:
                status = 'high' if value > ref_range['max'] else 'low'

                # Check if critical (>2x outside range)
                if value > ref_range['max'] * 2 or value < ref_range['min'] * 0.5:
                    analysis['critical_values'].append({
                        'test': test,
                        'value': value,
                        'range': f"{ref_range['min']}-{ref_range['max']}",
                        'severity': 'critical'
                    })
                else:
                    analysis['abnormal_values'].append({
                        'test': test,
                        'value': value,
                        'range': f"{ref_range['min']}-{ref_range['max']}",
                        'severity': 'abnormal'
                    })

            analysis['results'][test] = {
                'value': value,
                'unit': ref_range['unit'],
                'reference_range': f"{ref_range['min']}-{ref_range['max']}",
                'status': status
            }

        # Generate summary
        total_tests = len(lab_results)
        abnormal_count = len(analysis['abnormal_values'])
        critical_count = len(analysis['critical_values'])

        if critical_count > 0:
            analysis['summary'] = f"⚠️ CRITICAL: {critical_count} values require immediate attention"
        elif abnormal_count > 0:
            analysis['summary'] = f"⚠️ {abnormal_count} abnormal values detected"
        else:
            analysis['summary'] = "✅ All values within normal range"

        # Generate recommendations
        analysis['recommendations'] = self._generate_recommendations(analysis)

        logger.info(f"Lab analysis complete: {analysis['summary']}")

        return analysis

    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """Generate recommendations based on analysis"""
        recommendations = []

        # Critical values
        if len(analysis['critical_values']) > 0:
            recommendations.append("🚨 IMMEDIATE veterinary attention required")
            recommendations.append("Repeat tests to confirm results")

            for item in analysis['critical_values']:
                test = item['test']
                if test == 'Creatinine':
                    recommendations.append("Kidney function compromised - consider dialysis")
                elif test == 'Glucose':
                    recommendations.append("Check for diabetes - start insulin protocol")
                elif test == 'WBC':
                    recommendations.append("Severe infection or leukemia - start antibiotics")

        # Abnormal values
        elif len(analysis['abnormal_values']) > 0:
            recommendations.append("Schedule follow-up in 1-2 weeks")
            recommendations.append("Monitor symptoms closely")

            for item in analysis['abnormal_values']:
                test = item['test']
                if test == 'ALT' or test == 'AST':
                    recommendations.append("Liver enzymes elevated - consider liver support supplements")
                elif test == 'Glucose':
                    recommendations.append("Monitor blood sugar - consider dietary changes")
                elif test == 'Platelets':
                    recommendations.append("Check for bleeding disorders")

        else:
            recommendations.append("Continue regular monitoring")
            recommendations.append("Maintain current health regimen")

        return recommendations

    def compare_results(self, current: Dict[str, float], previous: Dict[str, float]) -> Dict:
        """
        Compare current results with previous

        Args:
            current: Current lab results
            previous: Previous lab results

        Returns:
            Comparison analysis
        """
        comparison = {
            'improved': [],
            'worsened': [],
            'stable': [],
            'new_abnormal': [],
            'resolved': []
        }

        for test in current:
            if test not in previous:
                continue

            current_value = current[test]
            previous_value = previous[test]
            change = current_value - previous_value
            percent_change = (change / previous_value) * 100 if previous_value != 0 else 0

            # Determine if moving toward normal range
            ref_range = self.reference_ranges.get(test)
            if ref_range:
                was_normal = ref_range['min'] <= previous_value <= ref_range['max']
                is_normal = ref_range['min'] <= current_value <= ref_range['max']

                if was_normal and is_normal:
                    comparison['stable'].append(test)
                elif not was_normal and is_normal:
                    comparison['resolved'].append(test)
                elif was_normal and not is_normal:
                    comparison['new_abnormal'].append(test)
                else:
                    # Both abnormal - check if improving
                    prev_distance = min(abs(previous_value - ref_range['min']), 
                                      abs(previous_value - ref_range['max']))
                    curr_distance = min(abs(current_value - ref_range['min']),
                                      abs(current_value - ref_range['max']))

                    if curr_distance < prev_distance:
                        comparison['improved'].append(test)
                    else:
                        comparison['worsened'].append(test)

        return comparison
