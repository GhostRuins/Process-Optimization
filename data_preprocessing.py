"""
Data Preprocessing Module for Operational Intelligence Dashboard

This module handles data loading, simulation of missing parameters,
and feature engineering for chemical manufacturing process analysis.

Author: Generated for Operational Intelligence Dashboard
Purpose: Consulting case study - modular data preprocessing for manufacturing analytics
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict
import logging
from datetime import datetime, timedelta

# Import external data module
from external_data import (
    integrate_external_data,
    calculate_energy_consumption_with_external,
    calculate_energy_cost_with_pricing
)

# Configure logging for consulting case study documentation
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_or_simulate_dataset(
    file_path: Optional[str] = None,
    n_samples: int = 1000,
    random_state: int = 42
) -> Tuple[pd.DataFrame, str]:
    """
    Load dataset from file or generate synthetic manufacturing data.
    
    This function is designed for consulting case studies where you may need
    to work with either real client data or simulated data for demonstrations.
    
    Args:
        file_path: Path to CSV file with manufacturing data. If None, generates synthetic data.
        n_samples: Number of samples to generate if creating synthetic data.
        random_state: Random seed for reproducibility.
        
    Returns:
        Tuple of (dataframe, source_description)
        
    Business Context:
        In a real consulting engagement, this would connect to client databases,
        SCADA systems, or manufacturing execution systems (MES).
    """
    np.random.seed(random_state)
    
    if file_path and Path(file_path).exists():
        logger.info(f"Loading dataset from: {file_path}")
        data = pd.read_csv(file_path)
        source = f"Loaded from {file_path}"
    else:
        logger.info(f"Generating synthetic manufacturing dataset with {n_samples} samples")
        # Generate realistic chemical manufacturing process data
        # This simulates a batch reactor process
        
        # Core process parameters - realistic distributions for chemical manufacturing
        # Temperature: Optimal around 185-195°C for typical reactions
        temperature = np.random.normal(185, 25, n_samples).clip(120, 250)
        
        # Pressure: Optimal around 5-6 bar for typical batch reactors
        pressure = np.random.normal(5.5, 1.2, n_samples).clip(2, 9)
        
        # Catalyst concentration: Optimal around 0.35-0.40 (35-40% by weight)
        catalyst_concentration = np.random.normal(0.35, 0.08, n_samples).clip(0.1, 0.55)
        
        # Simulate flow rate based on process parameters
        # Higher temperature and pressure typically increase flow rate
        # Catalyst concentration affects viscosity and flow characteristics
        flow_rate_base = (
            55 +  # Base flow rate (L/min)
            0.25 * (temperature - 185) +  # Temperature effect
            4 * (pressure - 5.5) +  # Pressure effect
            18 * (catalyst_concentration - 0.35)  # Catalyst effect
        )
        flow_rate = flow_rate_base + np.random.normal(0, 7, n_samples)
        flow_rate = flow_rate.clip(15, 140)  # Realistic bounds
        
        # Note: Energy consumption will be calculated during preprocessing
        # using external data (ambient temperature, energy prices) for more realistic modeling
        # For now, create a placeholder that will be recalculated
        energy_consumption = np.random.normal(150, 30, n_samples).clip(50, 300)
        
        # Calculate yield based on process parameters with realistic relationships
        # Yield is influenced by multiple factors with optimal operating windows
        # This simulates a chemical reaction where yield depends on:
        # 1. Temperature: Optimal around 185-195°C (too low = slow reaction, too high = side reactions)
        # 2. Pressure: Optimal around 5.5-6 bar (higher pressure favors reaction, but diminishing returns)
        # 3. Catalyst: Optimal around 0.35-0.40 (too little = slow, too much = waste/side reactions)
        # 4. Flow rate: Optimal around 55-65 L/min (affects mixing and residence time)
        # 5. Interactions: Temperature and catalyst interact (higher temp needs more catalyst)
        
        # Temperature effect: Parabolic with optimal around 190°C
        temp_optimal = 190
        temp_effect = -0.015 * (temperature - temp_optimal)**2
        # Temperature too low (<150°C) or too high (>230°C) severely reduces yield
        temp_penalty = np.where(temperature < 150, -15, 0)
        temp_penalty = np.where(temperature > 230, -20, temp_penalty)
        
        # Pressure effect: Diminishing returns, optimal around 5.5-6 bar
        pressure_effect = 8 * (pressure - 4.0) - 0.5 * (pressure - 5.5)**2
        pressure_effect = np.clip(pressure_effect, -10, 12)  # Bounded effect
        
        # Catalyst effect: Optimal around 0.35-0.40, with diminishing returns
        catalyst_optimal = 0.37
        catalyst_effect = 25 * (catalyst_concentration - 0.15) - 30 * (catalyst_concentration - catalyst_optimal)**2
        catalyst_effect = np.clip(catalyst_effect, -8, 15)  # Bounded effect
        
        # Flow rate effect: Optimal around 60 L/min (affects mixing efficiency)
        flow_optimal = 60
        flow_effect = -0.08 * (flow_rate - flow_optimal)**2
        flow_effect = np.clip(flow_effect, -15, 0)  # Flow rate deviation only hurts yield
        
        # Interaction effects: Temperature and catalyst work together
        temp_catalyst_interaction = 0.5 * (temperature - temp_optimal) * (catalyst_concentration - catalyst_optimal)
        temp_catalyst_interaction = np.clip(temp_catalyst_interaction, -5, 5)
        
        # Base yield when all parameters are optimal
        base_yield = 88
        
        # Calculate total yield
        yield_base = (
            base_yield +
            temp_effect +
            temp_penalty +
            pressure_effect +
            catalyst_effect +
            flow_effect +
            temp_catalyst_interaction
        )
        
        # Add realistic process noise (measurement error, minor variations)
        yield_percent = yield_base + np.random.normal(0, 4, n_samples)
        yield_percent = yield_percent.clip(35, 98)  # Realistic yield range for chemical processes
        
        # Create timestamp for time series analysis
        start_date = datetime(2024, 1, 1)
        timestamps = [start_date + timedelta(hours=i*2) for i in range(n_samples)]
        
        data = pd.DataFrame({
            'timestamp': timestamps,
            'temperature': temperature,
            'pressure': pressure,
            'catalyst_concentration': catalyst_concentration,
            'flow_rate': flow_rate,
            'energy_consumption': energy_consumption,
            'yield': yield_percent
        })
        
        source = f"Synthetic dataset ({n_samples} samples)"
    
    logger.info(f"Dataset loaded: {len(data)} records, {len(data.columns)} columns")
    return data, source


def calculate_energy_cost(
    data: pd.DataFrame,
    energy_col: str = 'energy_consumption',
    unit_price: float = 0.10
) -> pd.Series:
    """
    Calculate energy cost from energy consumption.
    
    Business Context:
        Energy cost is a critical operational KPI. This calculation allows
        for different electricity rates (peak/off-peak, regional variations).
        
    Args:
        data: DataFrame containing energy consumption data
        energy_col: Column name containing energy consumption values (kWh)
        unit_price: Cost per kWh (default $0.10/kWh, typical industrial rate)
        
    Returns:
        Series with energy cost values
    """
    if energy_col not in data.columns:
        raise ValueError(f"Energy column '{energy_col}' not found in dataset")
    
    energy_cost = data[energy_col] * unit_price
    logger.info(f"Calculated energy cost using ${unit_price:.2f}/kWh")
    return energy_cost


def calculate_downtime_percentage(
    data: pd.DataFrame,
    anomaly_col: Optional[str] = None,
    yield_col: str = 'yield',
    yield_threshold: float = 70.0
) -> float:
    """
    Calculate downtime percentage based on anomalies or low-yield runs.
    
    Business Context:
        Downtime represents non-productive manufacturing time. In this context,
        we define downtime as periods where yield is below acceptable threshold
        or when anomalies are detected (indicating process issues).
        
    Args:
        data: DataFrame with process data
        anomaly_col: Column name for anomaly flags (if available)
        yield_col: Column name for yield values
        yield_threshold: Yield percentage below which run is considered downtime
        
    Returns:
        Downtime percentage (0-100)
    """
    if anomaly_col and anomaly_col in data.columns:
        # Use anomaly detection if available
        downtime_count = data[anomaly_col].sum()
    else:
        # Use yield threshold as proxy for downtime
        downtime_count = (data[yield_col] < yield_threshold).sum()
    
    downtime_pct = (downtime_count / len(data)) * 100
    logger.info(f"Calculated downtime: {downtime_pct:.2f}% ({downtime_count} low-yield/anomalous runs)")
    return downtime_pct


def preprocess_data(
    data: pd.DataFrame,
    energy_unit_price: float = 0.10,
    yield_threshold: float = 70.0
) -> pd.DataFrame:
    """
    Complete data preprocessing pipeline.
    
    This is the main function that orchestrates all preprocessing steps.
    Designed for consulting case studies with clear, documented transformations.
    
    Args:
        data: Raw manufacturing dataset
        energy_unit_price: Cost per kWh for energy cost calculation
        yield_threshold: Yield threshold for downtime calculation
        
    Returns:
        Preprocessed DataFrame with all engineered features
    """
    logger.info("Starting data preprocessing pipeline")
    data = data.copy()
    
    # Standardize column names (business-friendly)
    data.columns = [col.lower().replace(' ', '_').replace('-', '_') for col in data.columns]
    
    # Handle missing values
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())
    
    # Remove duplicates
    initial_count = len(data)
    data = data.drop_duplicates()
    removed = initial_count - len(data)
    if removed > 0:
        logger.info(f"Removed {removed} duplicate records")
    
    # Note: Flow rate is only used if it exists in the dataset
    # For uploaded datasets, flow_rate will not be simulated
    # Only synthetic data generation creates flow_rate
    
    # Integrate external data (energy prices, ambient temperature) before calculating energy consumption
    logger.info("Integrating external data (energy prices, ambient temperature)")
    data = integrate_external_data(data, base_energy_price=energy_unit_price)
    
    # Always recalculate energy consumption using external data for more realistic modeling
    # This replaces any pre-existing energy_consumption values with calculations based on
    # process parameters AND external factors (ambient temperature)
    logger.info("Calculating energy_consumption based on process parameters and external factors")
    data['energy_consumption'] = calculate_energy_consumption_with_external(data)
    
    # Calculate energy cost using time-varying prices from external data
    if 'energy_price' in data.columns:
        data['energy_cost'] = calculate_energy_cost_with_pricing(data)
    else:
        # Fallback to simple calculation if external data not available
        data['energy_cost'] = calculate_energy_cost(data, unit_price=energy_unit_price)
    
    # Add timestamp if not present (for time series analysis)
    if 'timestamp' not in data.columns:
        start_date = datetime(2024, 1, 1)
        data['timestamp'] = [start_date + timedelta(hours=i*2) for i in range(len(data))]
    
    # Ensure yield column exists - case-insensitive search
    if 'yield' not in data.columns:
        # Try alternative names (case-insensitive)
        yield_names = ['yield', 'reaction_yield', 'yield_percent', 'reaction_yield_percent']
        
        # Create a lowercase mapping of column names for case-insensitive search
        col_lower_map = {col.lower(): col for col in data.columns}
        
        for name in yield_names:
            # Check exact match first
            if name in data.columns:
                data['yield'] = data[name]
                break
            # Check case-insensitive match
            elif name.lower() in col_lower_map:
                data['yield'] = data[col_lower_map[name.lower()]]
                logger.info(f"Found yield column '{col_lower_map[name.lower()]}' (case-insensitive match for '{name}')")
                break
        
        # If still not found, search for any column containing 'yield' (case-insensitive)
        if 'yield' not in data.columns:
            for col in data.columns:
                if 'yield' in col.lower():
                    data['yield'] = data[col]
                    logger.info(f"Found yield column '{col}' (contains 'yield')")
                    break
        
        if 'yield' not in data.columns:
            # Use last numeric column as yield if nothing else found
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                data['yield'] = data[numeric_cols[-1]]
                logger.warning(f"Using '{numeric_cols[-1]}' as yield column")
    
    logger.info(f"Preprocessing complete: {len(data)} records, {len(data.columns)} columns")
    return data


def calculate_business_metrics(data: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate key business metrics for dashboard KPIs.
    
    Business Context:
        These metrics are what executives and plant managers care about:
        - Average yield (process efficiency)
        - Downtime percentage (operational availability)
        - Energy cost (operational expense)
        
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        Dictionary with business metrics
    """
    metrics = {
        'average_yield': float(data['yield'].mean()),
        'total_energy_cost': float(data['energy_cost'].sum()),
        'average_energy_cost_per_run': float(data['energy_cost'].mean()),
        'total_energy_consumption': float(data['energy_consumption'].sum()),
        'average_energy_consumption': float(data['energy_consumption'].mean()),
    }
    
    # Calculate downtime percentage
    if 'anomaly' in data.columns:
        downtime_pct = calculate_downtime_percentage(data, anomaly_col='anomaly')
    else:
        downtime_pct = calculate_downtime_percentage(data, yield_col='yield')
    
    metrics['downtime_percentage'] = downtime_pct
    
    logger.info("Business metrics calculated")
    return metrics


