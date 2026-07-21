"""
================================================================================
CODE 1: BERT4NILM DISAGGREGATION - WEEKLY VERSION ✅ (IMPROVED)
================================================================================
Complete pipeline with WEEKLY data support:
  ✅ Process full week of aggregate power (8 days)
  ✅ Disaggregate all appliances for entire week
  ✅ Extract user habits from weekly patterns
  ✅ Daily breakdown statistics
  ✅ Weekday vs Weekend analysis
  ✅ Weekly energy consumption tracking
  ✅ Enhanced visualizations for weekly data
  ✅ DTYPE FIX: float64 for model compatibility
  ✅ IMPROVED: Dynamic kettle flexibility based on actual usage patterns

IMPROVEMENT (v2):
  - Kettle flexibility is now DYNAMIC (not hardcoded as 'none')
  - Based on actual usage frequency (daily_cycles)
  - Infrequent users (< 0.5 cycles/day) → 'high' flexibility
  - Average users (0.5-1.5 cycles/day) → 'moderate' flexibility
  - Frequent users (≥ 5 cycles/day) → 'very_low' flexibility
  - Allows optimization for infrequent kettle users

Input:  aggregate_power_current.csv (UK-DALE 2014-08-08 to 2014-08-15)
Output: 
  - disaggregated_power_weekly.json
  - user_habits_weekly.json
  - weekly_disaggregation_full.png
  - weekly_disaggregation_daily.png
  - weekly_energy_breakdown.png
================================================================================
"""

import numpy as np
import pandas as pd
import json
import torch
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import os
import sys
from pathlib import Path

# Add project paths
project_root = r'D:\project_NILM\sources_codes\BERT4NILM'
sys.path.insert(0, project_root)

from model import BERT4NILM
from dataset import UK_DALE_Dataset
from utils import set_template


class BERTDisaggregatorWeekly:
    """
    Weekly BERT4NILM disaggregator - processes full week of data
    """
    
    def __init__(self, 
                 model_dir: str = r'D:\project_NILM\sources_codes\BERT4NILM\nudging_Cost_optimization\model',
                 window_size: int = 480,
                 stride: int = 240,
                 device: str = 'cpu',
                 start_date: str = '2014-08-08'):
        
        self.model_dir = model_dir
        self.window_size = window_size
        self.stride = stride
        self.device = device
        self.start_date = start_date
        
        # Sample rate
        self.sample_rate_seconds = 6
        self.samples_per_hour = 3600 // self.sample_rate_seconds  # 600
        self.samples_per_day = self.samples_per_hour * 24  # 14,400
        
        # 5 appliances
        self.appliances = ['kettle', 'fridge', 'washing_machine', 'microwave', 'dishwasher']
        
        # Thresholds from BERT4NILM paper (UK-DALE)
        self.thresholds = {
            'kettle': 2000,
            'fridge': 50,
            'washing_machine': 20,
            'microwave': 200,
            'dishwasher': 10
        }
        
        # Max power cutoffs (for denormalization)
        self.cutoffs = {
            'kettle': 3100,
            'fridge': 300,
            'washing_machine': 2500,
            'microwave': 3000,
            'dishwasher': 2500
        }
        
        # Min ON durations (samples at 6s sampling)
        self.min_on = {
            'kettle': 2,           # 12 seconds
            'fridge': 10,          # 60 seconds
            'washing_machine': 300,  # 1800 seconds (30 min)
            'microwave': 2,        # 12 seconds
            'dishwasher': 300      # 1800 seconds (30 min)
        }
        
        # Min OFF durations
        self.min_off = {
            'kettle': 0,
            'fridge': 2,           # 12 seconds
            'washing_machine': 26,   # 160 seconds
            'microwave': 5,        # 30 seconds
            'dishwasher': 300      # 1800 seconds
        }
        
        self.models = {}
        self.normalization_stats = {}
        
        print(f"\n{'='*80}")
        print("BERT4NILM DISAGGREGATOR - WEEKLY VERSION")
        print(f"{'='*80}")
        print(f"Window size: {window_size}")
        print(f"Stride: {stride}")
        print(f"Device: {device}")
        print(f"Start date: {start_date}")
        print(f"Model directory: {model_dir}")
        
        self._load_models_and_stats()
    
    def _load_models_and_stats(self):
        """Load models and normalization statistics"""
        
        print(f"\n[LOADING MODELS]")
        
        for appliance in self.appliances:
            model_path = os.path.join(self.model_dir, appliance, 'best_acc_model.pth')
            
            if not os.path.exists(model_path):
                print(f"  ⚠ {appliance:20s}: Model not found")
                continue
            
            try:
                # Create model configuration
                class Args:
                    appliance_names = [appliance]
                    window_size = self.window_size
                    device = self.device
                    dataset_code = 'uk_dale'
                    batch_size = 1
                    drop_out = 0.1
                    output_size = 1
                    normalize = 'mean'
                    sampling = '6s'
                
                args = Args()
                set_template(args)
                
                # Load model
                model = BERT4NILM(args)
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model.eval()
                self.models[appliance] = model
                
                # Get normalization stats
                x_mean, x_std = self._get_normalization_stats(args, appliance)
                self.normalization_stats[appliance] = {'mean': x_mean, 'std': x_std}
                
                print(f"  ✓ {appliance:20s} loaded (mean={x_mean:.1f}, std={x_std:.1f})")
                
            except Exception as e:
                print(f"  ✗ {appliance:20s}: Failed - {e}")
    
    def _get_normalization_stats(self, args, appliance) -> Tuple[float, float]:
        """Get normalization statistics from training"""
        
        stats_file = Path(self.model_dir) / appliance / 'normalization_stats.json'
        
        if stats_file.exists():
            with open(stats_file, 'r') as f:
                stats = json.load(f)
            return stats['x_mean'], stats['x_std']
        else:
            # Use UK-DALE defaults
            print(f"    Using default UK-DALE normalization stats")
            return 522.0, 814.0
    
    def disaggregate_from_file(self, csv_path: str) -> Dict[str, np.ndarray]:
        """Disaggregate weekly data from CSV"""
        
        print(f"\n{'='*80}")
        print("LOADING & VERIFYING WEEKLY AGGREGATE POWER")
        print(f"{'='*80}")
        
        # Check file
        if not os.path.exists(csv_path):
            print(f"❌ File not found: {csv_path}")
            return {}
        
        # Load data
        df = pd.read_csv(csv_path)
        series = df['power'].values if 'power' in df.columns else df.iloc[:, -1].values
        series = np.asarray(series, dtype=float)
        
        # Truncate to complete days only
        num_complete_days = len(series) // self.samples_per_day
        series = series[:num_complete_days * self.samples_per_day]
        
        # Calculate days
        num_days = len(series) / self.samples_per_day
        num_hours = len(series) / self.samples_per_hour
        
        # Verify data quality
        print(f"\n[DATA VERIFICATION]")
        print(f"  Samples:   {len(series):,}")
        print(f"  Duration:  {num_days:.1f} days ({num_hours:.1f} hours)")
        print(f"  Min:       {series.min():>6.0f} W")
        print(f"  Max:       {series.max():>6.0f} W")
        print(f"  Mean:      {series.mean():>6.0f} W")
        print(f"  Energy:    {np.sum(series)*self.sample_rate_seconds/3600/1000:.2f} kWh")
        
        # Check for high-power events
        kettle_events = np.sum(series > 2000)
        print(f"\n  High-power events detected:")
        print(f"    > 2000W (kettle): {kettle_events}")
        
        if series.max() < 1000:
            print(f"\n  ⚠️  WARNING: Max power too low for UK-DALE data!")
            print(f"     Expected kettle spikes ~3000-4700W")
        else:
            print(f"  ✓ Data quality OK")
        
        # Disaggregate each appliance
        print(f"\n{'='*80}")
        print("DISAGGREGATION (WEEKLY DATA)")
        print(f"{'='*80}")
        
        disaggregated = {}
        
        for appliance in self.appliances:
            if appliance not in self.models:
                print(f"  ⚠ {appliance:20s}: No model available")
                disaggregated[appliance] = np.zeros(len(series))
                continue
            
            print(f"  → {appliance}...")
            
            model = self.models[appliance]
            stats = self.normalization_stats[appliance]
            
            # STEP 1: Normalize input using training statistics
            x_mean = stats['mean']
            x_std = stats['std']
            series_normalized = (series - x_mean) / x_std
            
            # STEP 2: Create sliding windows
            starts = list(range(0, len(series_normalized) - self.window_size + 1, self.stride))
            if len(starts) > 0 and starts[-1] + self.window_size < len(series_normalized):
                starts.append(len(series_normalized) - self.window_size)
            
            if len(starts) == 0:
                disaggregated[appliance] = np.zeros(len(series))
                print(f"      ❌ Input too short")
                continue
            
            print(f"      Creating {len(starts)} windows...")
            windows = np.stack([series_normalized[s:s+self.window_size] for s in starts])
            
            # ✅ CRITICAL FIX: Use float64 to match model weights
            windows_tensor = torch.tensor(windows, dtype=torch.float64, device=self.device)
            
            # STEP 3: Model inference (batch processing for efficiency)
            print(f"      Running inference...")
            predictions = []
            batch_size = 32
            with torch.no_grad():
                for i in range(0, len(windows_tensor), batch_size):
                    batch = windows_tensor[i:i+batch_size]
                    out = model(batch)
                    predictions.append(out.cpu().numpy())
            
            pred_windows = np.concatenate(predictions, axis=0)
            
            # STEP 4: Denormalize output (multiply by cutoff)
            cutoff = self.cutoffs[appliance]
            pred_windows = pred_windows * cutoff
            
            # STEP 5: Clip to valid range
            pred_windows = np.clip(pred_windows, 0, cutoff)
            
            # STEP 6: Overlap-add reconstruction
            print(f"      Reconstructing signal...")
            output = np.zeros(len(series))
            counts = np.zeros(len(series))
            
            for start, pred_window in zip(starts, pred_windows):
                end = start + self.window_size
                output[start:end] += pred_window.squeeze()
                counts[start:end] += 1
            
            # Average overlapping regions
            output = np.divide(output, counts, where=counts>0, out=np.zeros_like(output))
            
            # STEP 7: Apply status filtering
            status = self._compute_status(output, appliance)
            output_filtered = output * status
            
            # STEP 7.5: Apply power scaling for dishwasher (empirically determined)
            if appliance == 'dishwasher':
                scale_factor = 1.4
                mask = output_filtered > self.thresholds[appliance]
                output_filtered[mask] = output_filtered[mask] * scale_factor
                output_filtered = np.minimum(output_filtered, self.cutoffs[appliance])
            
            # STEP 8: Small value filtering
            output_filtered[output_filtered < 5] = 0
            
            disaggregated[appliance] = output_filtered
            
            # Statistics
            active_points = np.sum(status > 0)
            active_hours = active_points * self.sample_rate_seconds / 3600
            energy = np.sum(output_filtered) * self.sample_rate_seconds / 3600 / 1000
            
            print(f"      ✓ Max: {output_filtered.max():.0f}W, "
                  f"Mean: {output_filtered.mean():.0f}W, "
                  f"Active: {active_hours:.1f}h, "
                  f"Energy: {energy:.2f}kWh")
        
        return disaggregated
    
    def _compute_status(self, data: np.ndarray, appliance: str) -> np.ndarray:
        """Compute ON/OFF status with min on/off filtering"""
        
        threshold = self.thresholds[appliance]
        min_on = self.min_on[appliance]
        min_off = self.min_off[appliance]
        
        # Initial binary status
        initial_status = data >= threshold
        status_diff = np.diff(initial_status.astype(int))
        events_idx = status_diff.nonzero()[0] + 1
        
        if len(events_idx) == 0:
            return initial_status.astype(int)
        
        # Add boundaries
        if initial_status[0]:
            events_idx = np.insert(events_idx, 0, 0)
        if initial_status[-1]:
            events_idx = np.append(events_idx, len(initial_status))
        
        # Pair up events
        events_idx = events_idx.reshape((-1, 2))
        on_events = events_idx[:, 0].copy()
        off_events = events_idx[:, 1].copy()
        
        # Filter by min_off
        if len(on_events) > 0:
            off_duration = on_events[1:] - off_events[:-1]
            off_duration = np.insert(off_duration, 0, 1000)
            on_events = on_events[off_duration > min_off]
            off_events = off_events[np.roll(off_duration, -1) > min_off]
            
            # Filter by min_on
            on_duration = off_events - on_events
            on_events = on_events[on_duration >= min_on]
            off_events = off_events[on_duration >= min_on]
        
        # Build final status
        status = np.zeros_like(data, dtype=int)
        for on, off in zip(on_events, off_events):
            status[on:off] = 1
        
        return status
    
    def extract_weekly_habits(self, disaggregated: Dict[str, np.ndarray]) -> Dict:
        """Extract user habits from weekly data with enhanced analysis"""
        
        print(f"\n{'='*80}")
        print("EXTRACTING WEEKLY USER HABITS")
        print(f"{'='*80}")
        
        num_days = len(next(iter(disaggregated.values()))) / self.samples_per_day
        
        print(f"  Analyzing {num_days:.1f} days of data")
        
        habits = {}
        total_weekly_kwh = 0
        daily_breakdowns = []
        
        for appliance, power_signal in disaggregated.items():
            if power_signal is None or len(power_signal) == 0:
                continue
            
            print(f"\n  → Analyzing {appliance}...")
            
            # === WEEKLY STATISTICS ===
            
            # 1. Peak hours (24-hour aggregated)
            hourly_mean = np.zeros(24)
            for hour in range(24):
                hour_mask = []
                for day in range(int(num_days)):
                    start_idx = day * self.samples_per_day + hour * self.samples_per_hour
                    end_idx = start_idx + self.samples_per_hour
                    if end_idx <= len(power_signal):
                        hour_mask.extend(range(start_idx, end_idx))
                if hour_mask:
                    hourly_mean[hour] = np.mean(power_signal[hour_mask])
            
            peak_hours = np.argsort(hourly_mean)[-3:][::-1].tolist()
            
            # 2. Daily cycles (average per day)
            threshold = self.thresholds[appliance]
            running = power_signal > (threshold * 0.15)
            
            cycles = 0
            in_cycle = False
            for is_running in running:
                if is_running and not in_cycle:
                    cycles += 1
                    in_cycle = True
                elif not is_running:
                    in_cycle = False
            
            avg_cycles_per_day = cycles / max(num_days, 1)
            
            # 3. Average power when ON
            usage_power = power_signal[power_signal > threshold * 0.15]
            avg_power = np.mean(usage_power) if len(usage_power) > 0 else 0
            
            # 4. Daily breakdown (energy per day) - moved before weekly calc
            daily_energies = []
            for day in range(int(num_days)):
                start_idx = day * self.samples_per_day
                end_idx = min(start_idx + self.samples_per_day, len(power_signal))
                day_data = power_signal[start_idx:end_idx]
                day_energy = np.sum(day_data) * self.sample_rate_seconds / 3600 / 1000
                daily_energies.append(day_energy)
            
            # 6. Weekday vs Weekend analysis
            # Assuming start_date is Friday (2014-08-08)
            start_dt = pd.to_datetime(self.start_date)
            weekday_energy = []
            weekend_energy = []
            
            for day_idx in range(int(num_days)):
                current_date = start_dt + timedelta(days=day_idx)
                day_energy = daily_energies[day_idx]
                
                if current_date.weekday() < 5:  # Monday=0, Friday=4
                    weekday_energy.append(day_energy)
                else:
                    weekend_energy.append(day_energy)
            
            avg_weekday = np.mean(weekday_energy) if weekday_energy else 0
            avg_weekend = np.mean(weekend_energy) if weekend_energy else 0
            
            # Calculate proper weekly total: weekday*5 + weekend*2
            weekly_consumption_kwh = (avg_weekday * 5) + (avg_weekend * 2)
            daily_avg_kwh = weekly_consumption_kwh / 7  # Average across 7 days
            total_weekly_kwh += weekly_consumption_kwh
            
            # 7. Flexibility assessment (IMPROVED - Dynamic kettle flexibility)
            if appliance == 'fridge':
                flexibility = 'none'  # Continuous operation
            # Dynamic flexibility based on usage frequency
            elif avg_cycles_per_day < 0.5:
                flexibility = 'very_high'
            elif avg_cycles_per_day < 1.5:
                flexibility = 'high'
            elif avg_cycles_per_day < 3:
                flexibility = 'moderate'
            elif avg_cycles_per_day < 5:
                flexibility = 'low'
            else:
                flexibility = 'very_low'
            
            # Apply appliance-specific adjustments for immediate-demand appliances
            if appliance == 'kettle' and flexibility in ['very_high', 'high']:
                # Kettle: reduce flexibility by one level (immediate demand nature)
                flexibility_map = {'very_high': 'high', 'high': 'moderate'}
                flexibility = flexibility_map.get(flexibility, flexibility)
            elif appliance == 'microwave' and flexibility in ['very_high', 'high']:
                # Microwave: reduce flexibility by one level (meal-time dependency)
                flexibility_map = {'very_high': 'high', 'high': 'moderate'}
                flexibility = flexibility_map.get(flexibility, flexibility)
            
            # 8. Usage pattern (consistency)
            daily_variation = np.std(daily_energies) / (np.mean(daily_energies) + 1e-6)
            if daily_variation < 0.2:
                pattern = 'very_consistent'
            elif daily_variation < 0.5:
                pattern = 'consistent'
            elif daily_variation < 0.8:
                pattern = 'variable'
            else:
                pattern = 'highly_variable'
            
            habits[appliance] = {
                'peak_hours': peak_hours,
                'peak_consumption_w': [float(round(hourly_mean[h], 1)) for h in peak_hours],
                'weekly_cycles': round(cycles, 0),
                'avg_cycles_per_day': round(avg_cycles_per_day, 2),
                'avg_power_when_on_w': round(avg_power, 1),
                'weekly_consumption_kwh': round(weekly_consumption_kwh, 3),
                'daily_avg_kwh': round(daily_avg_kwh, 3),
                'daily_energies_kwh': [round(e, 3) for e in daily_energies],
                'avg_weekday_kwh': round(avg_weekday, 3),
                'avg_weekend_kwh': round(avg_weekend, 3),
                'weekday_vs_weekend_ratio': round(avg_weekday / (avg_weekend + 1e-6), 2),
                'operating_threshold_w': threshold,
                'flexibility': flexibility,
                'usage_pattern': pattern,
                'daily_variation_coef': round(daily_variation, 2),
                'avg_power_kw': round(avg_power / 1000, 3)  # For CODE2
            }
            
            print(f"      Weekly: {weekly_consumption_kwh:.2f} kWh")
            print(f"      Daily avg: {daily_avg_kwh:.2f} kWh/day")
            print(f"      Cycles/day: {avg_cycles_per_day:.1f}")
            print(f"      Pattern: {pattern}")
            print(f"      Weekday vs Weekend: {avg_weekday:.2f} vs {avg_weekend:.2f} kWh")
        
        # User profile classification
        daily_avg_total = total_weekly_kwh / num_days
        if daily_avg_total < 8:
            user_profile = 'Light'
        elif daily_avg_total < 15:
            user_profile = 'Medium'
        elif daily_avg_total < 25:
            user_profile = 'Heavy'
        else:
            user_profile = 'Very Heavy'
        
        print(f"\n  👤 User Profile: {user_profile}")
        print(f"     Weekly total: {total_weekly_kwh:.2f} kWh")
        print(f"     Daily average: {daily_avg_total:.2f} kWh/day")
        
        return {
            'timestamp': datetime.now().isoformat(),
            'analysis_period': f'{num_days:.1f} days',
            'start_date': self.start_date,
            'user_profile': user_profile,
            'total_weekly_consumption_kwh': round(total_weekly_kwh, 2),
            'avg_daily_consumption_kwh': round(daily_avg_total, 2),
            'habits': habits
        }
    
    def save_results(self, disaggregated: Dict[str, np.ndarray], habits: Dict):
        """Save weekly results to JSON"""
        
        print(f"\n{'='*80}")
        print("SAVING WEEKLY RESULTS")
        print(f"{'='*80}")
        
        # Save disaggregated (can be large for weekly data)
        output = {
            'timestamp': datetime.now().isoformat(),
            'analysis_period': habits['analysis_period'],
            'start_date': self.start_date,
            'sample_count': len(next(iter(disaggregated.values()))),
            'disaggregated': {app: power.tolist() for app, power in disaggregated.items()}
        }
        
        with open('disaggregated_power_weekly.json', 'w') as f:
            json.dump(output, f)
        print(f"✓ Saved disaggregated_power_weekly.json")
        
        # Save habits
        with open('user_habits_weekly.json', 'w') as f:
            json.dump(habits, f, indent=2)
        print(f"✓ Saved user_habits_weekly.json")
    
    def visualize_weekly_results(self, aggregate: np.ndarray, disaggregated: Dict[str, np.ndarray]):
        """Create weekly visualizations"""
        
        print(f"\n{'='*80}")
        print("CREATING WEEKLY VISUALIZATIONS")
        print(f"{'='*80}")
        
        num_days = len(aggregate) / self.samples_per_day
        
        # Color scheme
        colors = {
            'kettle': '#ef4444',
            'fridge': '#3b82f6',
            'washing_machine': '#8b5cf6',
            'microwave': '#f59e0b',
            'dishwasher': '#10b981'
        }
        
        # 1. Full week stacked plot
        print(f"  Creating full week plot...")
        fig, axes = plt.subplots(6, 1, figsize=(18, 14))
        
        # Truncate aggregate to match disaggregated data length
        if disaggregated:
            first_appliance = next(iter(disaggregated))
            disagg_len = len(disaggregated[first_appliance])
            aggregate = aggregate[:disagg_len]
        
        time_hours = np.arange(len(aggregate)) / self.samples_per_hour
        
        # Aggregate
        axes[0].plot(time_hours, aggregate, 'k-', linewidth=0.8)
        axes[0].fill_between(time_hours, 0, aggregate, alpha=0.2, color='black')
        axes[0].set_ylabel('Power (W)', fontweight='bold')
        axes[0].set_title(f'Weekly Aggregate Power', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Add day separators
        for day in range(1, int(num_days)):
            axes[0].axvline(day * 24, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
        
        # Each appliance
        for idx, appliance in enumerate(self.appliances):
            ax = axes[idx+1]
            
            if appliance in disaggregated:
                power = disaggregated[appliance]
                color = colors[appliance]
                threshold = self.thresholds[appliance]
                
                ax.fill_between(time_hours, 0, power, color=color, alpha=0.4)
                ax.plot(time_hours, power, color=color, linewidth=0.8)
                ax.axhline(threshold, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
                
                # Day separators
                for day in range(1, int(num_days)):
                    ax.axvline(day * 24, color='gray', linestyle=':', linewidth=0.5, alpha=0.3)
                
                ax.set_ylabel('Power (W)', fontweight='bold')
                ax.set_title(f'{appliance.replace("_", " ").title()}', fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3)
                
                # Stats box
                stats = f"Max: {power.max():.0f}W | Mean: {power.mean():.0f}W"
                ax.text(0.01, 0.95, stats, transform=ax.transAxes,
                       verticalalignment='top', fontsize=9,
                       bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))
        
        # Format X-axis with day labels and hour markers
        start_dt = pd.to_datetime(self.start_date)
        
        # Create tick positions and labels for each day
        xticks = []
        xticklabels = []
        
        for day in range(int(num_days)):
            # Tick at start of each day (midnight)
            hour_pos = day * 24
            xticks.append(hour_pos)
            
            current_date = start_dt + timedelta(days=day)
            day_date = current_date.strftime('%m-%d')
            
            # Format: "Day 1 | 08-08 | H:0"
            label = f"Day {day+1}\n{day_date}\n(H:{hour_pos})"
            xticklabels.append(label)
        
        # Add final tick at end
        final_hour = int(num_days) * 24
        xticks.append(final_hour)
        xticklabels.append(f"End\n(H:{final_hour})")
        
        # Apply X-axis formatting to all subplots
        for ax in axes:
            ax.set_xticks(xticks)
            ax.set_xticklabels(xticklabels, fontsize=9, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
            
            # Add bold red vertical lines at day boundaries
            for day in range(1, int(num_days)):
                boundary_hour = day * 24
                ax.axvline(boundary_hour, color='red', linestyle='--', linewidth=2, alpha=0.8)
                # Add subtle background shading for day regions
                if day % 2 == 0:
                    ax.axvspan((day-1)*24, day*24, alpha=0.05, color='gray')
        
        axes[-1].set_xlabel('Time (hours) - Each vertical RED LINE = 1 Day Boundary', 
                           fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('weekly_disaggregation_full.png', dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved weekly_disaggregation_full.png")
        plt.close()
        
        # 2. Daily breakdown plot
        print(f"  Creating daily breakdown plot...")
        num_complete_days = int(num_days)
        
        if num_complete_days >= 1:
            fig, axes = plt.subplots(num_complete_days, 1, figsize=(16, 3 * num_complete_days))
            
            if num_complete_days == 1:
                axes = [axes]
            
            start_date = pd.to_datetime(self.start_date)
            
            for day_idx in range(num_complete_days):
                ax = axes[day_idx]
                
                start_idx = day_idx * self.samples_per_day
                end_idx = start_idx + self.samples_per_day
                
                day_aggregate = aggregate[start_idx:end_idx]
                time_axis = np.arange(len(day_aggregate)) / self.samples_per_hour
                
                current_date = start_date + timedelta(days=day_idx)
                day_label = current_date.strftime('%Y-%m-%d (%A)')
                
                # Plot aggregate
                ax.plot(time_axis, day_aggregate, 'k-', linewidth=1)
                ax.fill_between(time_axis, 0, day_aggregate, alpha=0.2, color='black')
                
                # Plot appliances stacked
                bottom = np.zeros(len(day_aggregate))
                for appliance in self.appliances:
                    if appliance in disaggregated:
                        day_power = disaggregated[appliance][start_idx:end_idx]
                        ax.fill_between(time_axis, bottom, bottom + day_power, 
                                       alpha=0.5, color=colors[appliance], label=appliance)
                        bottom += day_power
                
                ax.set_ylabel('Power (W)', fontsize=10, fontweight='bold')
                ax.set_title(f'Day {day_idx + 1}: {day_label}', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3)
                ax.set_xlim(0, 24)
                ax.legend(loc='upper right', fontsize=8)
                
                # Daily energy
                day_energy = np.sum(day_aggregate) * self.sample_rate_seconds / 3600 / 1000
                stats = f"Energy: {day_energy:.2f} kWh"
                ax.text(0.02, 0.95, stats, transform=ax.transAxes,
                       verticalalignment='top', fontsize=9,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
            
            axes[-1].set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
            plt.tight_layout()
            plt.savefig('weekly_disaggregation_daily.png', dpi=150, bbox_inches='tight')
            print(f"  ✓ Saved weekly_disaggregation_daily.png")
            plt.close()
        
        # 3. Energy breakdown pie chart
        print(f"  Creating energy breakdown chart...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Weekly energy by appliance
        appliance_energies = {}
        for appliance, power in disaggregated.items():
            energy = np.sum(power) * self.sample_rate_seconds / 3600 / 1000
            if energy > 0.01:  # Only include significant consumers
                appliance_energies[appliance] = energy
        
        if appliance_energies:
            labels = [a.replace('_', ' ').title() for a in appliance_energies.keys()]
            sizes = list(appliance_energies.values())
            colors_list = [colors[a] for a in appliance_energies.keys()]
            
            ax1.pie(sizes, labels=labels, colors=colors_list, autopct='%1.1f%%',
                   startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
            ax1.set_title('Weekly Energy Distribution by Appliance', fontsize=12, fontweight='bold')
        
        # Daily energy trend
        daily_totals = []
        day_labels = []
        start_date = pd.to_datetime(self.start_date)
        
        for day_idx in range(int(num_days)):
            start_idx = day_idx * self.samples_per_day
            end_idx = min(start_idx + self.samples_per_day, len(aggregate))
            day_energy = np.sum(aggregate[start_idx:end_idx]) * self.sample_rate_seconds / 3600 / 1000
            daily_totals.append(day_energy)
            
            current_date = start_date + timedelta(days=day_idx)
            day_labels.append(current_date.strftime('%a\n%m-%d'))
        
        ax2.bar(range(len(daily_totals)), daily_totals, color='#2196F3', alpha=0.7)
        ax2.set_xlabel('Day', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Energy (kWh)', fontsize=11, fontweight='bold')
        ax2.set_title('Daily Total Energy Consumption', fontsize=12, fontweight='bold')
        ax2.set_xticks(range(len(daily_totals)))
        ax2.set_xticklabels(day_labels, fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add average line
        avg_energy = np.mean(daily_totals)
        ax2.axhline(avg_energy, color='red', linestyle='--', linewidth=2, label=f'Avg: {avg_energy:.2f} kWh')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('weekly_energy_breakdown.png', dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved weekly_energy_breakdown.png")
        plt.close()


def main():
    """Main execution for weekly disaggregation"""
    
    print("\n" + "="*80)
    print("CODE 1: BERT4NILM WEEKLY DISAGGREGATION")
    print("="*80)
    
    # Configuration
    MODEL_DIR = r'D:\project_NILM\sources_codes\BERT4NILM\nudging_Cost_optimization\model'
    CSV_PATH = 'aggregate_power_current.csv'  # Weekly CSV from smart_meter_weekly.py
    START_DATE = '2014-08-15'  # Friday
    
    # Initialize
    disaggregator = BERTDisaggregatorWeekly(
        model_dir=MODEL_DIR,
        window_size=480,
        stride=240,
        device='cpu',
        start_date=START_DATE
    )
    
    # Disaggregate
    disaggregated = disaggregator.disaggregate_from_file(CSV_PATH)
    
    if not disaggregated:
        print("\n❌ Disaggregation failed")
        return
    
    # Extract weekly habits
    habits = disaggregator.extract_weekly_habits(disaggregated)
    
    # Save results
    disaggregator.save_results(disaggregated, habits)
    
    # Visualize
    df = pd.read_csv(CSV_PATH)
    aggregate = df['power'].values if 'power' in df.columns else df.iloc[:, -1].values
    disaggregator.visualize_weekly_results(aggregate, disaggregated)
    
    # Summary
    print("\n" + "="*80)
    print("✅ WEEKLY DISAGGREGATION COMPLETE")
    print("="*80)
    print(f"\n👤 USER PROFILE: {habits['user_profile']}")
    print(f"   Analysis period: {habits['analysis_period']}")
    print(f"   Weekly total: {habits['total_weekly_consumption_kwh']:.2f} kWh")
    print(f"   Daily average: {habits['avg_daily_consumption_kwh']:.2f} kWh/day")
    
    print(f"\n📊 APPLIANCE BREAKDOWN:")
    for app, habit in habits['habits'].items():
        print(f"\n  {app.upper().replace('_', ' ')}:")
        print(f"    Weekly:      {habit['weekly_consumption_kwh']:.2f} kWh")
        print(f"    Daily avg:   {habit['daily_avg_kwh']:.2f} kWh/day")
        print(f"    Cycles/day:  {habit['avg_cycles_per_day']:.1f}")
        print(f"    Pattern:     {habit['usage_pattern']}")
        print(f"    Weekday:     {habit['avg_weekday_kwh']:.2f} kWh/day")
        print(f"    Weekend:     {habit['avg_weekend_kwh']:.2f} kWh/day")
        print(f"    Flexibility: {habit['flexibility']}")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()