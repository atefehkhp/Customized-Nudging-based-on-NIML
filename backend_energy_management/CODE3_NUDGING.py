"""
CODE 3: NUDGING ENGINE - FIXED
Compares: CODE2 Optimal Schedule vs Historical Habits
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import Dict, List
from datetime import datetime

plt.style.use('seaborn-v0_8-darkgrid')


class NudgingEngine:
    def __init__(self):
        self.output_dir = 'nudging_charts'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def load_optimization(self, filepath='optimization_results.json'):
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def load_habits(self, filepath='user_habits_weekly.json'):
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def load_tariffs(self):
        try:
            buy_df = pd.read_excel('1day_buy_price.xlsx', sheet_name=0, engine='openpyxl')
            sell_df = pd.read_excel('1day_sell_price.xlsx', sheet_name=0, engine='openpyxl')
            first_date = buy_df['Date'].iloc[0]
            buy_today = buy_df[buy_df['Date'] == first_date].sort_values('Hour')
            sell_today = sell_df[sell_df['Date'] == first_date].sort_values('Hour')
            buy_tariffs = (buy_today['€/MWh'].values / 1000)[:24]
            sell_tariffs = (sell_today['€/MWh'].values / 1000)[:24]
            return buy_tariffs, sell_tariffs
        except:
            buy_tariffs = np.array([0.08 + 0.04 * np.sin(np.pi * (h - 6) / 12) for h in range(24)])
            buy_tariffs = np.maximum(buy_tariffs, 0.05)
            sell_tariffs = np.full(24, 0.097)
            return buy_tariffs, sell_tariffs
    
    def calculate_savings(self, schedule_dict, habits_data, buy_tariffs, preferences=None):
        """Extract CODE2 scheduled hours and compare to historical - ONLY SELECTED APPLIANCES"""
        
        habits = habits_data.get('habits', {})
        savings_by_app = {}
        
        # CRITICAL: Only process appliances the user selected
        appliances_to_check = []
        if preferences:
            appliances_to_check = [a for a in preferences.get('appliances_to_run', []) 
                                  if 'fridge' not in a.lower()]
        
        # Return empty if no appliances selected
        if not appliances_to_check:
            print("⚠️ No flexible appliances selected for analysis")
            return {}
        
        print(f"✓ Analyzing {len(appliances_to_check)} selected appliances: {appliances_to_check}")
        
        TIME_MAP = {
            'MORNING': (6, 12), 'AFTERNOON': (12, 18), 'EVENING': (18, 22),
            'NIGHT': (22, 6), 'ANYTIME': (0, 24)
        }
        time_prefs = preferences.get('time_preferences', {}) if preferences else {}
        
        for app in appliances_to_check:
            # Get historical habit
            if app in habits:
                power = habits[app].get('avg_power_when_on_w', 1000) / 1000
                peak_hours = habits[app].get('peak_hours', [16])
                historical_hour = peak_hours[0] if peak_hours else 16
            else:
                power = 2.0
                historical_hour = 16
            
            # Get CODE2 scheduled hour
            code2_scheduled_hour = None
            for hour_str, hour_data in schedule_dict.items():
                appliances_on = hour_data.get('appliance', {})
                if app in appliances_on and appliances_on[app].get('on', 0) > 0.5:
                    code2_scheduled_hour = int(hour_str)
                    break
            
            # If not scheduled, find best hour in allowed period
            if code2_scheduled_hour is None:
                user_period = time_prefs.get(app, 'ANYTIME')
                start_h, end_h = TIME_MAP.get(user_period, (0, 24))
                allowed_hours = list(range(start_h, end_h))
                
                min_tariff = float('inf')
                code2_scheduled_hour = allowed_hours[0]
                
                for hour in allowed_hours:
                    if hour < len(buy_tariffs):
                        if buy_tariffs[hour] < min_tariff:
                            min_tariff = buy_tariffs[hour]
                            code2_scheduled_hour = hour
            
            user_period = time_prefs.get(app, 'ANYTIME')
            optimal_tariff = buy_tariffs[code2_scheduled_hour]
            historical_tariff = buy_tariffs[historical_hour]
            
            optimal_cost = optimal_tariff * power
            historical_cost = historical_tariff * power
            savings = historical_cost - optimal_cost
            savings_pct = (savings / historical_cost * 100) if historical_cost > 0 else 0
            
            savings_by_app[app] = {
                'optimal_hour': code2_scheduled_hour,
                'historical_hour': historical_hour,
                'user_period': user_period,
                'optimal_tariff': optimal_tariff,
                'historical_tariff': historical_tariff,
                'power_kw': power,
                'optimal_cost': optimal_cost,
                'historical_cost': historical_cost,
                'savings': savings,
                'savings_percent': savings_pct
            }
        
        return savings_by_app
    
    def generate_tariff_chart(self, buy_tariffs, savings_data, app):
        """Tariff comparison chart - ONLY selected appliances"""
        
        # Skip if appliance not in savings_data (not selected by user)
        if app not in savings_data or buy_tariffs is None or len(buy_tariffs) == 0:
            return None
        
        data = savings_data[app]
        hours = np.arange(24)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(hours, buy_tariffs, 'b-', linewidth=2, label='Hourly Tariff')
        ax.fill_between(hours, 0, buy_tariffs, alpha=0.1, color='blue')
        
        ax.axvline(x=data['optimal_hour'], color='green', linestyle='--', linewidth=2, 
                   label=f" ({data['optimal_hour']}:00)")
        ax.scatter([data['optimal_hour']], [data['optimal_tariff']], color='green', s=200, zorder=5)
        ax.text(data['optimal_hour'], data['optimal_tariff'] + 0.01, 
                f"€{data['optimal_tariff']:.4f}", ha='center', color='green', fontweight='bold')
        
        ax.axvline(x=data['historical_hour'], color='red', linestyle='--', linewidth=2,
                   label=f"Your Historical ({data['historical_hour']}:00)")
        ax.scatter([data['historical_hour']], [data['historical_tariff']], color='red', s=200, zorder=5)
        ax.text(data['historical_hour'], data['historical_tariff'] + 0.01,
                f"€{data['historical_tariff']:.4f}", ha='center', color='red', fontweight='bold')
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Tariff (€/kWh)', fontsize=12)
        title = f'{app.replace("_", " ").title()}: Optimal vs Your Historical\n'
        title += f'Savings: €{data["savings"]:.4f} ({data["savings_percent"]:.1f}%)'
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(hours)
        
        filename = os.path.join(self.output_dir, f'{app}_tariff_comparison.png')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        return filename
    
    def generate_cost_comparison(self, savings_data):
        """Cost comparison bar chart"""
        
        apps = list(savings_data.keys())
        optimal_costs = [savings_data[app]['optimal_cost'] for app in apps]
        historical_costs = [savings_data[app]['historical_cost'] for app in apps]
        
        x = np.arange(len(apps))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars1 = ax.bar(x - width/2, optimal_costs, width, label='Optimal Value', color='#4ECDC4')
        bars2 = ax.bar(x + width/2, historical_costs, width, label='Your Historical', color='#FF6B6B')
        
        for i, (opt, hist) in enumerate(zip(optimal_costs, historical_costs)):
            savings = hist - opt
            if savings > 0:
                pct = (savings / hist * 100) if hist > 0 else 0
                ax.text(i, max(opt, hist) + 0.01, f'Save {pct:.1f}%',
                       ha='center', fontsize=9, fontweight='bold', color='green',
                       bbox=dict(boxstyle='round', facecolor='#FFD93D', alpha=0.7))
        
        ax.set_ylabel('Cost (€)', fontsize=12)
        ax.set_xlabel('Appliance', fontsize=12)
        ax.set_title('Cost Comparison: Optimal vs Your Historical', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace('_', ' ').title() for a in apps], rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        filename = os.path.join(self.output_dir, 'cost_comparison.png')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        return filename
    
    def generate_nudges(self, savings_data):
        """Generate nudge messages"""
        
        nudges = []
        for app, data in sorted(savings_data.items(), key=lambda x: -x[1]['savings']):
            nudges.append({
                'appliance': app,
                'optimal_hour': data['optimal_hour'],
                'historical_hour': data['historical_hour'],
                'user_period': data.get('user_period', 'N/A'),
                'savings_eur': round(data['savings'], 4),
                'savings_percent': round(data['savings_percent'], 1),
                'daily': round(data['savings'], 4),
                'monthly': round(data['savings'] * 30, 2),
                'yearly': round(data['savings'] * 365, 2)
            })
        return nudges
    
    def save_output(self, nudges, savings_data, charts):
        """Save results"""
        
        output = {
            'timestamp': datetime.now().isoformat(),
            'nudges': nudges,
            'savings_summary': {
                'daily': round(sum([n['daily'] for n in nudges]), 4),
                'monthly': round(sum([n['monthly'] for n in nudges]), 2),
                'yearly': round(sum([n['yearly'] for n in nudges]), 2)
            },
            'charts': charts,
            'output_directory': self.output_dir
        }
        
        with open('nudging_results.json', 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        return output


def main():
    engine = NudgingEngine()
    
    try:
        results = engine.load_optimization()
        habits = engine.load_habits()
        buy_tariffs, _ = engine.load_tariffs()
        
        try:
            with open('user_preferences.json', 'r') as f:
                preferences = json.load(f)
        except:
            preferences = None
        
        schedule_dict = results.get('schedule', {})
        savings_data = engine.calculate_savings(schedule_dict, habits, buy_tariffs, preferences)
        
        if not savings_data:
            print("No appliances to analyze")
            return None
        
        charts = []
        for app in savings_data.keys():
            chart = engine.generate_tariff_chart(buy_tariffs, savings_data, app)
            if chart:
                charts.append(chart)
        
        chart = engine.generate_cost_comparison(savings_data)
        if chart:
            charts.append(chart)
        
        nudges = engine.generate_nudges(savings_data)
        output = engine.save_output(nudges, savings_data, charts)
        
        return output
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()