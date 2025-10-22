#!/usr/bin/env python3
"""
Toto Time Series Forecasting for LRU Cache Traffic

This module uses Datadog's real Toto foundation model to forecast cache traffic
and determine performance targets for the LRU cache optimization.
"""

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TotoForecaster:
    """Wrapper for real Toto time series forecasting model"""
    
    def __init__(self, model_path: str = "Datadog/Toto-Open-Base-1.0"):
        """Initialize the Toto forecaster"""
        self.model_path = model_path
        self.model = None
        self.forecaster = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._setup_toto_path()
        logger.info(f"Using device: {self.device}")
    
    def _setup_toto_path(self):
        """Add Toto to Python path if needed"""
        toto_path = Path.cwd()
        if toto_path.exists() and str(toto_path) not in sys.path:
            sys.path.insert(0, str(toto_path))
    
    def _load_model_if_needed(self):
        """Lazy load the model when first needed"""
        if self.model is None or self.forecaster is None:
            self._load_model()
    
    def _load_model(self):
        """Load the real Toto model"""
        try:
            # This can take a very long time on the first run as it downloads the model
            logger.info(f"Loading Toto model '{self.model_path}'. This may take several minutes on the first run...")
            
            from model.toto import Toto
            from inference.forecaster import TotoForecaster as TotoInferenceForecaster
            
            # Load and optionally compile model
            self.model = Toto.from_pretrained(self.model_path).to(self.device)
            if hasattr(self.model, 'compile'):
                self.model.compile()
            
            self.forecaster = TotoInferenceForecaster(self.model.model)
            logger.info("Toto model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Failed to import Toto modules: {e}")
            logger.error("Make sure you have the Toto repository cloned and in your Python path")
            logger.error("Run: python setup_toto.py")
            raise
    
    def forecast(self, 
                 historical_data: np.ndarray, 
                 horizon: int = 360,  # Default for 1-min data, 6 hours
                 confidence_level: float = 0.95,
                 time_interval_seconds: int = 60) -> Dict[str, np.ndarray]:
        """Generate forecast using real Toto model"""
        self._load_model_if_needed()
        
        logger.info(f"Generating forecast: {horizon} steps, {(horizon * time_interval_seconds) / 3600:.1f} hours, interval: {time_interval_seconds}s")
        
        # Cap context window as per Toto creators' advice
        MAX_CONTEXT_POINTS = 4096
        if len(historical_data) > MAX_CONTEXT_POINTS:
            logger.info(f"Historical data ({len(historical_data)} points) exceeds max context ({MAX_CONTEXT_POINTS}). "
                        f"Truncating to most recent {MAX_CONTEXT_POINTS} points.")
            historical_data = historical_data[-MAX_CONTEXT_POINTS:]
            
        # Normalize the input data
        mean = np.mean(historical_data)
        std = np.std(historical_data)
        if std == 0:
            std = 1.0  # Avoid division by zero
        normalized_data = (historical_data - mean) / std
        logger.info(f"Data normalization: mean={mean:,.0f}, std={std:,.0f}")
        
        # Prepare inputs
        inputs = self._prepare_inputs(normalized_data, time_interval_seconds)
        
        # Generate forecast with fewer samples for better stability
        forecast_result = self.forecaster.forecast(
            inputs,
            prediction_length=horizon,
            num_samples=256, 
            samples_per_batch=256,  
        )
        
        # Extract and denormalize results
        results = self._extract_results(forecast_result, confidence_level)
        
        # Denormalize the forecasts
        results['forecast'] = results['forecast'] * std + mean
        results['lower_bound'] = results['lower_bound'] * std + mean
        results['upper_bound'] = results['upper_bound'] * std + mean
        
        # Sanity check and clip unrealistic values
        results = self._sanity_check_forecast(results, historical_data)
        
        return results
    
    def _prepare_inputs(self, historical_data: np.ndarray, time_interval_seconds: int):
        """Prepare data for Toto model - matching the example more closely"""
        from data.util.dataset import MaskedTimeseries
        
        # Convert to tensor and add batch dimension
        input_series = torch.tensor(historical_data, dtype=torch.float32).unsqueeze(0).to(self.device)
        num_series, timesteps = input_series.shape
        
        # Use zeros for timestamps like in the example
        timestamp_seconds = torch.zeros(num_series, timesteps).to(self.device)
        
        logger.info(f"Input shape: {input_series.shape} ({timesteps} points spanning {timesteps * time_interval_seconds / 3600:.1f} hours)")
        logger.info(f"Input range (normalized): [{input_series.min():.3f}, {input_series.max():.3f}]")
        
        return MaskedTimeseries(
            series=input_series,
            padding_mask=torch.full_like(input_series, True, dtype=torch.bool),
            id_mask=torch.zeros_like(input_series),
            timestamp_seconds=timestamp_seconds,
            time_interval_seconds=torch.full((num_series,), time_interval_seconds, dtype=torch.float32).to(self.device),
        )
    
    def _extract_results(self, forecast_result, confidence_level: float) -> Dict[str, np.ndarray]:
        """Extract forecast results, ensuring they are always arrays."""
        # Squeeze and ensure results are at least 1D arrays for consistency
        median_pred = np.atleast_1d(forecast_result.median.cpu().numpy().squeeze())
        alpha = 1 - confidence_level
        lower = np.atleast_1d(forecast_result.quantile(alpha / 2).cpu().numpy().squeeze())
        upper = np.atleast_1d(forecast_result.quantile(1 - alpha / 2).cpu().numpy().squeeze())

        logger.info(f"Raw forecast range (normalized): [{np.min(median_pred):.3f}, {np.max(median_pred):.3f}]")
        logger.info(f"Raw CI width (normalized): {np.mean(upper - lower):.3f}")

        # Debug: Show sample statistics at a few time points
        try:
            # Squeeze samples to remove unnecessary dimensions
            samples = forecast_result.samples.cpu().numpy().squeeze()
            logger.info(f"Forecast samples original shape: {forecast_result.samples.shape}")

            # Ensure samples are 2D (num_samples, horizon) for consistent processing
            if len(samples.shape) == 1:
                samples = samples.reshape(-1, 1)  # Reshape (num_samples,) to (num_samples, 1)

            num_samples, horizon = samples.shape
            logger.info(f"Forecast samples shape for analysis: {samples.shape}")

            # Show statistics for first, middle, and last time points
            for idx_offset, label in [(0, "First"), (horizon // 2, "Middle"), (horizon - 1, "Last")]:
                # Ensure index is valid for the horizon
                idx_offset = min(idx_offset, horizon - 1)
                time_samples = samples[:, idx_offset]
                logger.info(f"\n{label} time point (t={idx_offset}):")
                logger.info(f"  Sample range: [{np.min(time_samples):.3f}, {np.max(time_samples):.3f}]")
                logger.info(f"  Sample std: {np.std(time_samples):.3f}")
                logger.info(f"  Percentiles - 2.5th: {np.percentile(time_samples, 2.5):.3f}, "
                           f"50th: {np.percentile(time_samples, 50):.3f}, "
                           f"97.5th: {np.percentile(time_samples, 97.5):.3f}")
        except Exception as e:
            logger.warning(f"Could not analyze samples: {e}")

        return {
            'forecast': median_pred,
            'lower_bound': lower,
            'upper_bound': upper,
            'confidence_level': confidence_level
        }
    
    def _sanity_check_forecast(self, forecast: Dict, historical_data: np.ndarray) -> Dict:
        """Apply sanity checks to forecast results"""
        # Calculate reasonable bounds based on historical data
        hist_min = np.min(historical_data)
        hist_max = np.max(historical_data)
        hist_mean = np.mean(historical_data)
        hist_std = np.std(historical_data)
        
        # More conservative bounds - allow for 2x growth and use 3-sigma for variation
        reasonable_min = max(0, hist_mean - 3 * hist_std)
        reasonable_max = min(hist_max * 2, hist_mean + 3 * hist_std)
        
        # Clip the forecasts
        original_forecast = forecast['forecast'].copy()
        forecast['forecast'] = np.clip(forecast['forecast'], reasonable_min, reasonable_max)
        forecast['lower_bound'] = np.clip(forecast['lower_bound'], reasonable_min, reasonable_max)
        forecast['upper_bound'] = np.clip(forecast['upper_bound'], reasonable_min, reasonable_max)
        
        # Log if significant clipping occurred
        clipped_pct = np.sum((original_forecast < reasonable_min) | (original_forecast > reasonable_max)) / len(original_forecast) * 100
        if clipped_pct > 5:
            logger.warning(f"Clipped {clipped_pct:.1f}% of forecast values to range [{reasonable_min:,.0f}, {reasonable_max:,.0f}]")
        
        return forecast


def load_traffic_data(filename: str) -> Tuple[np.ndarray, List[datetime]]:
    """Load traffic data from JSON file"""
    with open(filename, 'r') as f:
        data = json.load(f)
    
    timestamps = [datetime.fromisoformat(d['timestamp'].replace('Z', '+00:00')) for d in data]
    rps_values = np.array([d['rps'] for d in data])
    
    return rps_values, timestamps


def downsample_data(rps_values: np.ndarray, timestamps: List[datetime], 
                    original_interval_seconds: int, new_interval_seconds: int) -> Tuple[np.ndarray, List[datetime]]:
    """Downsample time series data by averaging RPS values over new intervals."""
    if new_interval_seconds <= original_interval_seconds or new_interval_seconds % original_interval_seconds != 0:
        logger.warning(f"New interval {new_interval_seconds}s must be a multiple of original interval {original_interval_seconds}s. No downsampling performed.")
        return rps_values, timestamps

    downsample_factor = new_interval_seconds // original_interval_seconds
    logger.info(f"Downsampling data by a factor of {downsample_factor} (from {original_interval_seconds}s to {new_interval_seconds}s intervals).")

    num_new_points = len(rps_values) // downsample_factor
    downsampled_rps = np.zeros(num_new_points)
    downsampled_timestamps = []

    for i in range(num_new_points):
        start_idx = i * downsample_factor
        end_idx = start_idx + downsample_factor
        downsampled_rps[i] = np.mean(rps_values[start_idx:end_idx])
        downsampled_timestamps.append(timestamps[start_idx])
    
    logger.info(f"Downsampled from {len(rps_values)} to {len(downsampled_rps)} points.")
    return downsampled_rps, downsampled_timestamps


def calculate_performance_target(forecast: Dict[str, np.ndarray], percentile: float = 95) -> float:
    """Calculate performance target from forecast with safety buffer"""
    # Use the upper bound at specified percentile for more conservative target
    upper_values = forecast['upper_bound']
    target = np.percentile(upper_values, percentile)
    
    # Add a smaller safety buffer since we're already using upper bound
    safety_buffer = 1.1  # 10% buffer
    target *= safety_buffer
    
    # Sanity check the target
    if target > 1e8:  # If target exceeds 100 million RPS, something is wrong
        logger.warning(f"Target {target:,.0f} seems unrealistic, capping at 100 million RPS")
        target = 1e8
    
    logger.info(f"Target: {target:,.0f} RPS (p{percentile} of upper bound + {(safety_buffer-1)*100:.0f}% buffer)")
    return target


def generate_forecast_plot(rps_values: np.ndarray, forecast: Dict, target: float, forecast_hours_duration: float, time_interval_seconds: int):
    """Generate and save forecast visualization"""
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(15, 8))
    
    # Historical data
    historical_time_points = np.arange(len(rps_values)) * time_interval_seconds / 3600 # Hours
    plt.plot(historical_time_points, rps_values, 'b-', label='Historical', alpha=0.7)
    
    # Forecast
    horizon_steps = len(forecast['forecast'])
    forecast_start_hour = historical_time_points[-1] + (time_interval_seconds / 3600) if len(historical_time_points) > 0 else 0
    forecast_time_points = forecast_start_hour + (np.arange(horizon_steps) * time_interval_seconds / 3600)
    
    plt.plot(forecast_time_points, forecast['forecast'], 'r-', label='Toto Forecast (Median)', linewidth=2)
    plt.fill_between(forecast_time_points, 
                     forecast['lower_bound'], 
                     forecast['upper_bound'], 
                     color='red', alpha=0.2, 
                     label=f'Toto {forecast["confidence_level"]*100:.0f}% Prediction Interval')
    
    # Target line
    plt.axhline(y=target, color='green', linestyle='--', linewidth=2, 
                label=f'Target: {target:,.0f} RPS')
    
    plt.xlabel('Time (hours)')
    plt.ylabel('Requests per Second')
    plt.title(f'Cache Traffic Forecast using Toto Model ({forecast_hours_duration:.0f} hours ahead)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig('toto_traffic_forecast.png', dpi=150)
    logger.info("Saved forecast plot to toto_traffic_forecast.png")


def save_results(rps_values: np.ndarray, forecast: Dict, target: float, horizon_steps: int, forecast_hours_duration: float, time_interval_seconds: int):
    """Save forecast results to JSON"""
    results = {
        "historical_stats": {
            "average_rps": float(np.mean(rps_values)),
            "peak_rps": float(np.max(rps_values)),
            "min_rps": float(np.min(rps_values)),
            "std_rps": float(np.std(rps_values)),
            "data_points": len(rps_values),
            "duration_hours": len(rps_values) * time_interval_seconds / 3600
        },
        "forecast_stats": {
            "average_rps": float(np.mean(forecast['forecast'])),
            "peak_rps": float(np.max(forecast['forecast'])),
            "min_rps": float(np.min(forecast['forecast'])),
            "horizon_steps": horizon_steps,
            "horizon_hours": forecast_hours_duration, # Use the duration directly
            "confidence_level": forecast['confidence_level']
        },
        "performance_target": float(target),
        "forecast_data": {
            "forecast": forecast['forecast'].tolist(),
            "lower_bound": forecast['lower_bound'].tolist(),
            "upper_bound": forecast['upper_bound'].tolist()
        },
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "model": "Toto",
            "time_interval_seconds": time_interval_seconds,
            "forecast_hours": forecast_hours_duration
        }
    }
    
    with open('toto_forecast_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("Saved forecast results to toto_forecast_results.json")
    return results


def main():
    """Main forecasting workflow"""
    ORIGINAL_DATA_INTERVAL_SECONDS = 60
    DOWNSAMPLE_TO_SECONDS = 300 # 5 minutes
    # DOWNSAMPLE_TO_SECONDS = ORIGINAL_DATA_INTERVAL_SECONDS # Uncomment to disable downsampling

    # Load data
    try:
        rps_values_orig, timestamps_orig = load_traffic_data("synthetic_traffic_data.json")
    except FileNotFoundError:
        logger.error("No traffic data found. Please run generate_traffic_data.py first.")
        return None
    
    logger.info(f"Loaded {len(rps_values_orig)} original data points ({len(rps_values_orig) * ORIGINAL_DATA_INTERVAL_SECONDS / 3600:.1f} hours at {ORIGINAL_DATA_INTERVAL_SECONDS}s interval).")

    # Downsample data
    current_interval_seconds = ORIGINAL_DATA_INTERVAL_SECONDS
    if DOWNSAMPLE_TO_SECONDS > ORIGINAL_DATA_INTERVAL_SECONDS:
        rps_values, timestamps = downsample_data(rps_values_orig, timestamps_orig, ORIGINAL_DATA_INTERVAL_SECONDS, DOWNSAMPLE_TO_SECONDS)
        current_interval_seconds = DOWNSAMPLE_TO_SECONDS
    else:
        rps_values, timestamps = rps_values_orig, timestamps_orig
        logger.info("No downsampling performed as new interval is not greater than original.")

    # Configure forecast for 48 hours
    forecast_hours_duration = 48
    # Calculate horizon in terms of number of steps based on the current data interval
    horizon_steps = int(forecast_hours_duration * 3600 / current_interval_seconds)
    logger.info(f"Forecasting {forecast_hours_duration} hours ahead = {horizon_steps} steps at {current_interval_seconds}s interval.")
    
    # Generate forecast
    forecaster = TotoForecaster()
    forecast = forecaster.forecast(rps_values, horizon=horizon_steps, time_interval_seconds=current_interval_seconds)
    
    # Calculate target
    target = calculate_performance_target(forecast)
    
    # Visualize
    generate_forecast_plot(rps_values, forecast, target, forecast_hours_duration, current_interval_seconds)
    
    # Save results
    results = save_results(rps_values, forecast, target, horizon_steps, forecast_hours_duration, current_interval_seconds)
    
    # Print summary
    print(f"\nToto Forecast Summary:")
    print(f"- Historical data points: {len(rps_values):,} (after potential downsampling)")
    print(f"- Historical avg RPS: {results['historical_stats']['average_rps']:,.0f}")
    print(f"- Forecast: {horizon_steps} steps ({forecast_hours_duration} hours at {current_interval_seconds}s interval)")
    print(f"- Target: {target:,.0f} RPS")
    print(f"- Forecast peak: {results['forecast_stats']['peak_rps']:,.0f} RPS")
    
    return target


if __name__ == "__main__":
    main() 