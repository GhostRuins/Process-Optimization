"""
Model Module for Operational Intelligence Dashboard

This module handles machine learning models for yield prediction and anomaly detection.
Uses Random Forest for both regression (yield prediction) and anomaly detection.

Author: Generated for Operational Intelligence Dashboard
Purpose: Consulting case study - ML models for manufacturing process optimization
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)
from typing import Tuple, Dict, List, Optional
import logging
import pickle
from pathlib import Path

# Configure logging for consulting case study documentation
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_yield_prediction_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 200,
    random_state: int = 42,
    test_size: float = 0.2
) -> Tuple[RandomForestRegressor, Dict]:
    """
    Train Random Forest model for yield prediction.
    
    Business Context:
        Yield prediction enables what-if scenario analysis and process optimization.
        This model helps manufacturing teams understand which parameters most impact yield.
        
    Args:
        X: Feature matrix (process parameters)
        y: Target variable (yield)
        n_estimators: Number of trees in Random Forest
        random_state: Random seed for reproducibility
        test_size: Proportion of data for testing
        
    Returns:
        Tuple of (trained_model, performance_metrics)
    """
    logger.info(f"Training yield prediction model with {n_estimators} estimators")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_depth=None,
        min_samples_split=5
    )
    
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'r2_train': float(r2_score(y_train, y_pred_train)),
        'r2_test': float(r2_score(y_test, y_pred_test)),
        'mse_train': float(mean_squared_error(y_train, y_pred_train)),
        'mse_test': float(mean_squared_error(y_test, y_pred_test)),
        'mae_train': float(mean_absolute_error(y_train, y_pred_train)),
        'mae_test': float(mean_absolute_error(y_test, y_pred_test)),
        'mape_test': float(mean_absolute_percentage_error(y_test, y_pred_test)),
    }
    
    # Cross-validation for robust performance estimate
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2', n_jobs=-1)
    metrics['r2_cv_mean'] = float(cv_scores.mean())
    metrics['r2_cv_std'] = float(cv_scores.std())
    
    logger.info(f"Model trained - R² (test): {metrics['r2_test']:.3f}, R² (CV): {metrics['r2_cv_mean']:.3f} ± {metrics['r2_cv_std']:.3f}")
    
    return model, metrics


def detect_anomalies(
    X: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect anomalies using Isolation Forest.
    
    Business Context:
        Anomaly detection identifies process deviations that could indicate:
        - Equipment malfunctions
        - Process control issues
        - Quality problems
        - Maintenance needs
        
    Args:
        X: Feature matrix (process parameters)
        contamination: Expected proportion of anomalies (0.05 = 5%)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (anomaly_labels, anomaly_scores)
        - anomaly_labels: 1 for normal, -1 for anomaly
        - anomaly_scores: Lower scores indicate more anomalous
    """
    logger.info(f"Detecting anomalies with contamination rate: {contamination:.2%}")
    
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100
    )
    
    anomaly_labels = iso_forest.fit_predict(X)
    anomaly_scores = iso_forest.score_samples(X)
    
    n_anomalies = (anomaly_labels == -1).sum()
    logger.info(f"Detected {n_anomalies} anomalies ({n_anomalies/len(X):.2%})")
    
    return anomaly_labels, anomaly_scores


def get_feature_importance(
    model: RandomForestRegressor,
    feature_names: List[str]
) -> pd.DataFrame:
    """
    Extract and rank feature importance from Random Forest model.
    
    Business Context:
        Feature importance tells us which process parameters have the most
        impact on yield. This guides optimization efforts and root cause analysis.
        
    Args:
        model: Trained Random Forest model
        feature_names: List of feature names
        
    Returns:
        DataFrame with features ranked by importance
    """
    importances = model.feature_importances_
    
    # Calculate standard deviation across trees for uncertainty estimate
    std_importances = np.std([tree.feature_importances_ for tree in model.estimators_], axis=0)
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
        'std': std_importances
    }).sort_values('importance', ascending=False)
    
    logger.info("Feature importance calculated")
    return importance_df


def predict_yield(
    model: RandomForestRegressor,
    feature_values: Dict[str, float],
    feature_names: List[str]
) -> Tuple[float, Dict[str, float]]:
    """
    Predict yield for given process parameters (what-if scenario).
    
    Business Context:
        This enables scenario planning and process optimization:
        "What if we increase temperature by 5°C? How would that affect yield?"
        
    Args:
        model: Trained Random Forest model
        feature_values: Dictionary of feature names to values
        feature_names: List of feature names in correct order
        
    Returns:
        Tuple of (predicted_yield, feature_contributions)
    """
    # Create input array in correct feature order
    X_input = np.array([[feature_values.get(feat, 0) for feat in feature_names]])
    
    # Predict
    prediction = model.predict(X_input)[0]
    
    # Estimate feature contributions (simplified - using feature importance)
    contributions = {}
    for i, feat in enumerate(feature_names):
        # Contribution is roughly importance * deviation from mean
        # This is a simplified approach; full SHAP values would be more accurate
        contributions[feat] = model.feature_importances_[i]
    
    logger.info(f"Yield prediction: {prediction:.2f}%")
    return float(prediction), contributions


def generate_anomaly_feature_importance(
    data: pd.DataFrame,
    anomalies: np.ndarray,
    feature_names: List[str]
) -> pd.DataFrame:
    """
    Analyze which features contribute most to anomalies.
    
    Business Context:
        Understanding anomaly drivers helps identify root causes and
        prioritize corrective actions.
        
    Args:
        data: DataFrame with process data
        anomalies: Array of anomaly labels (-1 for anomaly, 1 for normal)
        feature_names: List of feature names
        
    Returns:
        DataFrame with features ranked by anomaly contribution
    """
    # Convert anomaly labels to boolean
    is_anomaly = anomalies == -1
    
    if is_anomaly.sum() == 0:
        logger.warning("No anomalies detected - cannot calculate anomaly feature importance")
        return pd.DataFrame(columns=['feature', 'anomaly_contribution'])
    
    # Calculate mean difference between normal and anomalous runs
    normal_means = data[~is_anomaly][feature_names].mean()
    anomaly_means = data[is_anomaly][feature_names].mean()
    
    # Calculate percentage difference (normalized by normal mean)
    differences = ((anomaly_means - normal_means) / normal_means.abs()) * 100
    
    # Rank by absolute difference
    anomaly_importance = pd.DataFrame({
        'feature': feature_names,
        'anomaly_contribution': differences.abs(),
        'percent_difference': differences
    }).sort_values('anomaly_contribution', ascending=False)
    
    logger.info("Anomaly feature importance calculated")
    return anomaly_importance


def save_model(model: RandomForestRegressor, file_path: str):
    """Save trained model to disk for persistence."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {file_path}")


def load_model(file_path: str) -> RandomForestRegressor:
    """Load trained model from disk."""
    with open(file_path, 'rb') as f:
        model = pickle.load(f)
    logger.info(f"Model loaded from {file_path}")
    return model


