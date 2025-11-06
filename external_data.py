"""
External data integration for manufacturing process modeling.
Handles energy prices and ambient temperature simulation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_energy_price(
    timestamps: pd.Series,
    base_price: float = 0.10,
    time_of_day_variation: bool = True,
    seasonal_variation: bool = True
) -> pd.Series:
    """Generate energy prices with time-of-day and seasonal variations."""
    n = len(timestamps)
    prices = np.full(n, base_price)
    
    if not pd.api.types.is_datetime64_any_dtype(timestamps):
        try:
            timestamps_dt = pd.to_datetime(timestamps)
        except:
            logger.warning("Could not parse timestamps, using base price")
            return pd.Series(prices, index=timestamps.index)
    else:
        timestamps_dt = timestamps
    
    if time_of_day_variation:
        hours = timestamps_dt.dt.hour
        peak_mask = (hours >= 9) & (hours < 17)
        prices[peak_mask] *= 1.3
        prices[~peak_mask] *= 0.85
    
    if seasonal_variation:
        months = timestamps_dt.dt.month
        summer_mask = (months >= 6) & (months <= 8)
        prices[summer_mask] *= 1.15
        
        winter_mask = (months == 12) | (months <= 2)
        prices[winter_mask] *= 1.05
    
    prices += np.random.normal(0, base_price * 0.05, n)
    prices = np.maximum(prices, base_price * 0.5)
    
    logger.info(f"Energy prices: ${prices.mean():.3f}/kWh (${prices.min():.3f}-${prices.max():.3f}/kWh)")
    return pd.Series(prices, index=timestamps.index, name='energy_price')


def get_ambient_temperature(
    timestamps: pd.Series,
    base_temp: float = 20.0,
    seasonal_variation: bool = True,
    daily_variation: bool = True
) -> pd.Series:
    """Generate ambient temperature with seasonal and daily variations."""
    n = len(timestamps)
    temps = np.full(n, base_temp)
    
    if not pd.api.types.is_datetime64_any_dtype(timestamps):
        try:
            timestamps_dt = pd.to_datetime(timestamps)
        except:
            logger.warning("Could not parse timestamps, using base temperature")
            return pd.Series(temps, index=timestamps.index)
    else:
        timestamps_dt = timestamps
    
    if seasonal_variation:
        months = timestamps_dt.dt.month
        summer_mask = (months >= 6) & (months <= 8)
        temps[summer_mask] += 10
        
        winter_mask = (months == 12) | (months <= 2)
        temps[winter_mask] -= 8
        
        spring_fall_mask = ((months >= 3) & (months <= 5)) | ((months >= 9) & (months <= 11))
        temps[spring_fall_mask] += 2
    
    if daily_variation:
        hours = timestamps_dt.dt.hour
        day_mask = (hours >= 6) & (hours < 18)
        temps[day_mask] += 5
        temps[~day_mask] -= 3
    
    temps += np.random.normal(0, 2, n)
    
    logger.info(f"Ambient temps: {temps.mean():.1f}°C ({temps.min():.1f}-{temps.max():.1f}°C)")
    return pd.Series(temps, index=timestamps.index, name='ambient_temperature')


def integrate_external_data(
    data: pd.DataFrame,
    base_energy_price: float = 0.10,
    base_ambient_temp: float = 20.0
) -> pd.DataFrame:
    """Add energy prices and ambient temperature to the dataset."""
    data = data.copy()
    
    timestamp_col = None
    if 'timestamp' in data.columns:
        timestamp_col = 'timestamp'
    else:
        date_cols = [col for col in data.columns if 'time' in col.lower() or 'date' in col.lower()]
        if date_cols:
            timestamp_col = date_cols[0]
        else:
            logger.info("Creating timestamps for external data")
            data['timestamp'] = pd.date_range(start='2024-01-01', periods=len(data), freq='2H')
            timestamp_col = 'timestamp'
    
    timestamps = data[timestamp_col]
    
    energy_prices = get_energy_price(
        timestamps,
        base_price=base_energy_price
    )
    ambient_temps = get_ambient_temperature(
        timestamps,
        base_temp=base_ambient_temp
    )
    
    data['energy_price'] = energy_prices.values
    data['ambient_temperature'] = ambient_temps.values
    
    logger.info(f"Integrated external data: {len(data)} records")
    return data


def calculate_energy_consumption_with_external(
    data: pd.DataFrame,
    base_consumption: float = 100.0,
    temp_coef: float = 0.5,
    pressure_coef: float = 15.0,
    flow_rate_coef: float = 0.8,
    ambient_temp_coef: float = 2.0
) -> pd.Series:
    """Calculate energy consumption from process params and ambient conditions."""
    energy = np.full(len(data), base_consumption)
    
    if 'temperature' in data.columns:
        temp_mean = data['temperature'].mean()
        energy += temp_coef * (data['temperature'] - temp_mean)
    
    if 'pressure' in data.columns:
        pressure_mean = data['pressure'].mean()
        energy += pressure_coef * (data['pressure'] - pressure_mean)
    
    if 'flow_rate' in data.columns:
        flow_mean = data['flow_rate'].mean()
        energy += flow_rate_coef * (data['flow_rate'] - flow_mean)
    
    if 'ambient_temperature' in data.columns:
        ambient_mean = data['ambient_temperature'].mean()
        energy += ambient_temp_coef * (data['ambient_temperature'] - ambient_mean)
    
    energy += np.random.normal(0, 10, len(data))
    energy = np.clip(energy, 50, 300)
    
    return pd.Series(energy, index=data.index, name='energy_consumption')


def calculate_energy_cost_with_pricing(
    data: pd.DataFrame,
    energy_col: str = 'energy_consumption',
    price_col: str = 'energy_price'
) -> pd.Series:
    """Calculate energy cost from consumption and time-varying prices."""
    if energy_col not in data.columns:
        raise ValueError(f"Energy column '{energy_col}' not found in dataset")
    
    if price_col not in data.columns:
        logger.warning(f"Price column '{price_col}' not found, using default $0.10/kWh")
        energy_cost = data[energy_col] * 0.10
    else:
        energy_cost = data[energy_col] * data[price_col]
    
    logger.info(f"Energy cost: ${energy_cost.mean():.2f}/run")
    return energy_cost

