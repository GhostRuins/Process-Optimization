"""
Operational Intelligence Dashboard - Streamlit Application

This is the main Streamlit dashboard application for analyzing chemical manufacturing
process data. It integrates the data preprocessing and model modules to provide:

1. Summary KPIs (average yield, downtime %, energy cost)
2. Interactive charts (scatter plots, time series) using Plotly
3. Outlier detection table with feature importance
4. Recommendations section with optimization insights

Author: Generated for Operational Intelligence Dashboard
Purpose: Consulting case study - professional dashboard for manufacturing analytics

Usage:
    streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import io
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_preprocessing import (
    load_or_simulate_dataset,
    preprocess_data,
    calculate_business_metrics,
    calculate_downtime_percentage
)
from model import (
    train_yield_prediction_model,
    detect_anomalies,
    get_feature_importance,
    generate_anomaly_feature_importance,
    predict_yield
)

# Page configuration for professional appearance
st.set_page_config(
    page_title="Operational Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .recommendation-box {
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2ca02c;
        margin: 0.5rem 0;
    }
    /* Hide arrow from delta when delta_color is "off" */
    div[data-testid="stMetricDelta"] svg {
        display: none;
    }
    </style>
    """, unsafe_allow_html=True)


def load_data(n_samples: int = 1000, random_state: int = 42):
    """
    Load and preprocess simulated data.
    
    Business Context:
        Generates synthetic manufacturing process data for demonstrations
        and testing.
        
    Args:
        n_samples: Number of samples to generate
        random_state: Random seed for reproducibility
    """
    # Use simulated data
    data, source = load_or_simulate_dataset(
        file_path=None,
        n_samples=n_samples,
        random_state=random_state
    )
    data = preprocess_data(data)
    
    return data, source


@st.cache_resource
def train_models(data: pd.DataFrame, random_state: int = 42, contamination_rate: float = 0.05):
    """
    Train ML models with caching to avoid retraining on every interaction.
    
    Business Context:
        Model training is computationally expensive. Caching allows us to
        train once and reuse the models throughout the session.
        
    Args:
        data: Preprocessed DataFrame
        random_state: Random seed for reproducibility
        contamination_rate: Expected proportion of anomalies for detection
    """
    # Prepare features for modeling - dynamically select available columns
    # Include external variables (energy_price, ambient_temperature) if available
    preferred_features = [
        'temperature', 'pressure', 'catalyst_concentration', 'flow_rate', 
        'energy_consumption', 'energy_price', 'ambient_temperature'
    ]
    
    # Select only features that exist in the data
    feature_cols = [col for col in preferred_features if col in data.columns]
    
    # If we don't have enough features, try to use any numeric columns (except yield)
    if len(feature_cols) < 2:
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        # Remove yield and other non-feature columns
        exclude_cols = ['yield', 'energy_cost', 'anomaly', 'anomaly_score']
        feature_cols = [col for col in numeric_cols if col not in exclude_cols][:5]  # Take up to 5 numeric columns
    
    if len(feature_cols) == 0:
        raise ValueError("No suitable feature columns found in the dataset. Please ensure your data contains numeric columns.")
    
    # Ensure yield column exists
    if 'yield' not in data.columns:
        raise ValueError("Yield column not found. Please ensure your data contains a 'yield' column or use the synthetic dataset.")
    
    X = data[feature_cols]
    y = data['yield']
    
    # Train yield prediction model
    model, metrics = train_yield_prediction_model(
        X=X,
        y=y,
        n_estimators=200,
        random_state=random_state
    )
    
    # Detect anomalies with calculated or provided contamination rate
    anomaly_labels, anomaly_scores = detect_anomalies(
        X=X,
        contamination=contamination_rate,
        random_state=random_state
    )
    
    return model, metrics, anomaly_labels, anomaly_scores, feature_cols


def main():
    """
    Main dashboard application function.
    
    Business Context:
        This orchestrates the entire dashboard workflow:
        1. Data loading and preprocessing
        2. Model training and anomaly detection
        3. KPI calculation
        4. Visualization generation
        5. Recommendation generation
    """
    
    # Header
    st.markdown('<p class="main-header">📊 Operational Intelligence Dashboard</p>', unsafe_allow_html=True)
    st.markdown("**Chemical Manufacturing Process Analytics**")
    st.markdown("---")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.markdown("### Data Settings")
        
        st.markdown("**Simulation Settings**")
        
        n_samples = st.slider(
            "Number of Samples",
            min_value=500,
            max_value=5000,
            value=1000,
            step=100,
            help="Number of manufacturing runs to simulate"
        )
        
        random_state = st.number_input(
            "Random Seed",
            min_value=1,
            max_value=1000,
            value=42,
            help="For reproducible results"
        )
        
        st.markdown("---")
        st.markdown("### Outlier Detection")
        
        # For synthetic data: use direct outlier percentage slider
        outlier_rate = st.slider(
            "Outlier %",
            min_value=0.01,
            max_value=0.50,
            value=0.05,
            step=0.01,
            format="%.2f",
            help="Expected proportion of outliers (5% = 0.05). This sets the contamination rate for the IsolationForest model used to detect outliers in synthetic data."
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        **Operational Intelligence Dashboard**
        
        This dashboard analyzes chemical manufacturing process data
        to identify optimization opportunities and operational insights.
        
        Built for consulting case studies and manufacturing analytics.
        """)
    
    # Load data
    with st.spinner("Loading and preprocessing data..."):
        data, data_source = load_data(
            n_samples=n_samples, 
            random_state=random_state
        )
    
    st.success(f"✅ Data loaded: {data_source}")
    
    # For synthetic data: use the outlier rate slider value directly
    contamination_rate = outlier_rate
    st.info(f"📊 Using outlier rate: {contamination_rate:.2%} for synthetic data detection")
    
    # Train models
    try:
        with st.spinner("Training models and detecting outliers..."):
            model, model_metrics, anomaly_labels, anomaly_scores, feature_cols = train_models(
                data, random_state=random_state, contamination_rate=contamination_rate
            )
    except Exception as e:
        # If model training fails, show error
        st.error(f"❌ Error training models: {str(e)}")
        st.stop()
    
    # Add outlier information to data
    data['outlier'] = (anomaly_labels == -1)
    data['outlier_score'] = anomaly_scores
    # Keep 'anomaly' for backward compatibility with some functions
    data['anomaly'] = data['outlier']
    data['anomaly_score'] = data['outlier_score']
    
    # Calculate business metrics
    business_metrics = calculate_business_metrics(data)
    
    # Calculate data-driven comparisons for KPIs
    # Compare first half vs second half of data for trend analysis
    mid_point = len(data) // 2
    first_half_yield = data['yield'][:mid_point].mean()
    second_half_yield = data['yield'][mid_point:].mean()
    yield_trend = second_half_yield - first_half_yield
    
    first_half_downtime = calculate_downtime_percentage(data[:mid_point]) if 'anomaly' in data.columns else calculate_downtime_percentage(data[:mid_point], yield_col='yield')
    second_half_downtime = calculate_downtime_percentage(data[mid_point:]) if 'anomaly' in data.columns else calculate_downtime_percentage(data[mid_point:], yield_col='yield')
    downtime_trend = second_half_downtime - first_half_downtime
    
    # Calculate optimal yield (top 10% of runs) as a target
    optimal_yield = data['yield'].quantile(0.90)
    yield_gap = business_metrics['average_yield'] - optimal_yield
    
    # ==========================================
    # SECTION 1: KEY PERFORMANCE INDICATORS (KPIs)
    # ==========================================
    st.markdown("## 📈 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Average Yield",
            value=f"{business_metrics['average_yield']:.1f}%",
            delta=f"{yield_gap:+.1f}% vs optimal",
            delta_color="normal" if yield_gap >= -5 else "off",
            help=f"Average yield: {business_metrics['average_yield']:.1f}%. Optimal yield (90th percentile): {optimal_yield:.1f}%. Gap: {yield_gap:.1f}%"
        )
        st.caption(f"Target: {optimal_yield:.1f}% (90th percentile)")
    
    with col2:
        downtime_pct = business_metrics['downtime_percentage']
        st.metric(
            label="Downtime Percentage",
            value=f"{downtime_pct:.1f}%",
            delta=f"{downtime_trend:+.1f}% trend",
            delta_color="inverse",
            help=f"Current downtime: {downtime_pct:.1f}%. Trend: {downtime_trend:+.1f}% change from first half to second half of data"
        )
        st.caption(f"vs first half: {downtime_trend:+.1f}% change")
    
    with col3:
        st.metric(
            label="Total Energy Cost",
            value=f"${business_metrics['total_energy_cost']:,.0f}",
            delta=f"${business_metrics['average_energy_cost_per_run']:.2f}/run",
            delta_color="off",
            help=f"Total energy cost: ${business_metrics['total_energy_cost']:,.0f}. Average per run: ${business_metrics['average_energy_cost_per_run']:.2f}"
        )
    
    with col4:
        n_outliers = data['outlier'].sum()
        outlier_pct = (n_outliers/len(data)*100)
        st.metric(
            label="Outliers Detected",
            value=f"{n_outliers}",
            delta=f"{outlier_pct:.1f}%",
            delta_color="off",
            help=f"Number of outlier runs: {n_outliers} ({outlier_pct:.1f}% of total runs)"
        )
    
    st.markdown("---")
    
    # ==========================================
    # SECTION 2: INTERACTIVE CHARTS
    # ==========================================
    st.markdown("## 📊 Interactive Analytics")
    
    # Create tabs for different chart types - use session state to preserve active tab
    if 'active_tab' not in st.session_state:
        st.session_state.active_tab = 0
    
    tab_names = [
        "📈 Time Series Analysis",
        "🔍 Process Relationships",
        "🎯 Yield vs Parameters",
        "⚠️ Outlier Analysis"
    ]
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(tab_names)
    
    with tab1:
        st.markdown("### Time Series: Process Parameters Over Time")
        
        # Handle timestamps - synthetic data always uses dates
        data_time = data.copy()
        
        # For synthetic data: always use dates
        if 'timestamp' not in data_time.columns:
            data_time['timestamp'] = pd.date_range(start='2024-01-01', periods=len(data_time), freq='2H')
        x_axis_title = "Date"
        
        # Determine which columns are available for time series
        # Check for common process parameter columns (case-insensitive)
        available_cols = []
        numeric_cols = data_time.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['yield', 'energy_cost', 'outlier', 'outlier_score', 'anomaly', 'anomaly_score']
        process_params = ['temperature', 'pressure', 'catalyst_concentration', 'flow_rate', 'energy_consumption']
        
        # Add preferred columns if they exist
        for param in process_params:
            if param in data_time.columns:
                if param == 'temperature':
                    available_cols.append((param, 'Temperature', '#1f77b4', '°C'))
                elif param == 'pressure':
                    available_cols.append((param, 'Pressure', '#ff7f0e', 'bar'))
                elif param == 'catalyst_concentration':
                    available_cols.append((param, 'Catalyst Concentration', '#9467bd', ''))
                elif param == 'flow_rate':
                    available_cols.append((param, 'Flow Rate', '#8c564b', 'L/min'))
                elif param == 'energy_consumption':
                    available_cols.append((param, 'Energy Consumption', '#e377c2', 'kWh'))
        
        # If no preferred columns found, add other numeric columns (up to 3)
        if len(available_cols) == 0:
            other_cols = [col for col in numeric_cols if col not in exclude_cols and col != 'timestamp'][:3]
            for i, col in enumerate(other_cols):
                available_cols.append((col, col.replace('_', ' ').title(), f'#{i*3+1}77b4', ''))
        
        # Time series plot - use available columns or default to yield only
        n_plots = max(1, len(available_cols) + 1)  # +1 for yield
        plot_titles = [col[1] for col in available_cols] + ['Yield']
        
        fig_ts = make_subplots(
            rows=n_plots, cols=1,
            subplot_titles=plot_titles,
            vertical_spacing=0.08,
            shared_xaxes=True
        )
        
        # Add traces for available columns (no outlier markers on these)
        row_idx = 1
        for col_name, display_name, color, unit in available_cols:
            fig_ts.add_trace(
                go.Scatter(
                    x=data_time['timestamp'],
                    y=data_time[col_name],
                    mode='lines',
                    name=display_name,
                    line=dict(color=color, width=1),
                    hovertemplate=f'<b>{display_name}</b>: %{{y:.2f}} {unit}<extra></extra>'
                ),
                row=row_idx, col=1
            )
            
            y_axis_title = f"{display_name}"
            if unit:
                y_axis_title += f" ({unit})"
            fig_ts.update_yaxes(title_text=y_axis_title, row=row_idx, col=1)
            row_idx += 1
        
        # Add yield trace
        fig_ts.add_trace(
            go.Scatter(
                x=data_time['timestamp'],
                y=data_time['yield'],
                mode='lines+markers',
                name='Yield',
                line=dict(color='#2ca02c', width=2),
                marker=dict(size=4, color=data_time['yield'], colorscale='Viridis'),
                hovertemplate='<b>Yield</b>: %{y:.1f}%<extra></extra>'
            ),
            row=row_idx, col=1
        )
        
        # Highlight outliers on yield plot
        if 'outlier' in data_time.columns:
            outlier_data_ts = data_time[data_time['outlier']]
            if len(outlier_data_ts) > 0:
                fig_ts.add_trace(
                    go.Scatter(
                        x=outlier_data_ts['timestamp'],
                        y=outlier_data_ts['yield'],
                        mode='markers',
                        name='Outliers',
                        showlegend=False,  # Already shown in first plot
                        marker=dict(
                            symbol='x',
                            size=12,
                            color='red',
                            line=dict(width=2, color='darkred')
                        ),
                        hovertemplate='<b>OUTLIER</b><br>Yield: %{y:.1f}%<extra></extra>'
                    ),
                    row=row_idx, col=1
                )
        
        fig_ts.update_xaxes(title_text=x_axis_title, row=row_idx, col=1)
        fig_ts.update_yaxes(title_text="Yield (%)", row=row_idx, col=1)
        fig_ts.update_layout(
            height=1500,
            showlegend=True,
            hovermode='x unified',
            title_text="Process Parameters Time Series"
        )
        
        st.plotly_chart(fig_ts, use_container_width=True)
    
    with tab2:
        st.markdown("### Process Parameter Relationships")
        
        # Scatter plot matrix - use available numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['yield', 'energy_cost', 'anomaly', 'anomaly_score']
        param_options = [col for col in numeric_cols if col not in exclude_cols]
        
        if len(param_options) < 2:
            st.warning("⚠️ Not enough numeric columns for scatter plot. Please ensure your data contains numeric process parameters.")
            param_options = ['temperature', 'pressure']  # Fallback defaults
        
        # Set default indices safely
        x_default_idx = 0 if len(param_options) > 0 else 0
        y_default_idx = min(4, len(param_options) - 1) if len(param_options) > 1 else 0
        
        # Use key parameter to prevent tab reset when changing selectbox
        x_param = st.selectbox("X-Axis Parameter", param_options, index=x_default_idx, key="x_param_select")
        y_param = st.selectbox("Y-Axis Parameter", param_options, index=y_default_idx, key="y_param_select")
        
        # Verify columns exist before plotting
        if x_param not in data.columns or y_param not in data.columns:
            st.error(f"⚠️ Selected parameters not found in data. Available columns: {', '.join(data.columns.tolist())}")
            st.stop()
        
        # Build hover_data with available columns
        hover_cols = []
        if 'timestamp' in data.columns:
            hover_cols.append('timestamp')
        if 'outlier' in data.columns:
            hover_cols.append('outlier')
        
        fig_scatter = px.scatter(
            data,
            x=x_param,
            y=y_param,
            color='yield' if 'yield' in data.columns else None,
            size='yield' if 'yield' in data.columns else None,
            hover_data=hover_cols if hover_cols else None,
            color_continuous_scale='Viridis',
            title=f"{x_param.replace('_', ' ').title()} vs {y_param.replace('_', ' ').title()}",
            labels={
                x_param: x_param.replace('_', ' ').title(),
                y_param: y_param.replace('_', ' ').title(),
                'yield': 'Yield (%)'
            }
        )
        
        # Highlight outliers
        if 'outlier' in data.columns and data['outlier'].sum() > 0:
            outlier_data = data[data['outlier']]
            fig_scatter.add_trace(
                go.Scatter(
                    x=outlier_data[x_param],
                    y=outlier_data[y_param],
                    mode='markers',
                    name='Outliers',
                    marker=dict(
                        symbol='x',
                        size=15,
                        color='red',
                        line=dict(width=2, color='darkred')
                    ),
                    hovertemplate='<b>OUTLIER</b><extra></extra>'
                )
            )
        
        fig_scatter.update_layout(height=600)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with tab3:
        st.markdown("### Yield vs Process Parameters")
        
        # Feature importance visualization
        feature_importance_df = get_feature_importance(model, feature_cols)
        
        fig_importance = px.bar(
            feature_importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title="Feature Importance for Yield Prediction",
            labels={
                'importance': 'Importance Score',
                'feature': 'Process Parameter'
            },
            color='importance',
            color_continuous_scale='Blues'
        )
        fig_importance.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_importance, use_container_width=True)
        
        # Yield distribution
        fig_yield_dist = px.histogram(
            data,
            x='yield',
            nbins=30,
            title="Yield Distribution",
            labels={'yield': 'Yield (%)', 'count': 'Frequency'},
            color_discrete_sequence=['#2ca02c']
        )
        fig_yield_dist.update_layout(height=400)
        st.plotly_chart(fig_yield_dist, use_container_width=True)
    
    with tab4:
        st.markdown("### Outlier Analysis")
        
        # Outlier score distribution
        fig_outlier = px.histogram(
            data,
            x='outlier_score',
            color='outlier',
            nbins=50,
            title="Outlier Score Distribution",
            labels={
                'outlier_score': 'Outlier Score (lower = more outlier)',
                'count': 'Frequency'
            },
            color_discrete_map={True: 'red', False: 'blue'}
        )
        fig_outlier.update_layout(height=400)
        st.plotly_chart(fig_outlier, use_container_width=True)
        
        # Outlier by parameter - use available columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['yield', 'energy_cost', 'outlier', 'outlier_score', 'anomaly', 'anomaly_score']
        param_options_outlier = [col for col in numeric_cols if col not in exclude_cols]
        
        if len(param_options_outlier) == 0:
            param_options_outlier = ['temperature', 'pressure']  # Fallback
        
        col_select = st.selectbox(
            "Analyze outliers by parameter",
            param_options_outlier,
            index=0
        )
        
        fig_outlier_param = px.box(
            data,
            x='outlier',
            y=col_select,
            title=f"Outlier Distribution: {col_select.replace('_', ' ').title()}",
            labels={
                'outlier': 'Is Outlier',
                col_select: col_select.replace('_', ' ').title()
            },
            color='outlier',
            color_discrete_map={True: 'red', False: 'blue'}
        )
        fig_outlier_param.update_layout(height=400)
        st.plotly_chart(fig_outlier_param, use_container_width=True)
    
    st.markdown("---")
    
    # ==========================================
    # SECTION 3: OUTLIER TABLE
    # ==========================================
    st.markdown("## ⚠️ Detected Outliers")
    
    outlier_data = data[data['outlier']].copy()
    
    if len(outlier_data) > 0:
        # Calculate outlier feature importance
        outlier_feature_importance = generate_anomaly_feature_importance(
            data, anomaly_labels, feature_cols
        )
        
        # Display outlier feature importance
        st.markdown("### Top Parameters Contributing to Outliers")
        st.dataframe(
            outlier_feature_importance.head(10),
            use_container_width=True,
            hide_index=True
        )
        
        # Display outlier details table
        st.markdown("### Outlier Details")
        
        # Prepare table for display - only include columns that exist
        base_display_cols = ['timestamp', 'temperature', 'pressure', 'catalyst_concentration', 
                           'flow_rate', 'energy_consumption', 'yield', 'outlier_score']
        display_cols = [col for col in base_display_cols if col in outlier_data.columns]
        
        # If we don't have many columns, add any other numeric columns
        if len(display_cols) < 4:
            numeric_cols = outlier_data.select_dtypes(include=[np.number]).columns.tolist()
            additional_cols = [col for col in numeric_cols if col not in display_cols][:3]
            display_cols.extend(additional_cols)
        
        outlier_display = outlier_data[display_cols].copy()
        outlier_display = outlier_display.sort_values('outlier_score', ascending=True)
        if 'outlier_score' in outlier_display.columns:
            outlier_display['outlier_score'] = outlier_display['outlier_score'].round(4)
        
        st.dataframe(
            outlier_display,
            use_container_width=True,
            hide_index=True
        )
        
        # Download button for outlier data
        csv = outlier_display.to_csv(index=False)
        st.download_button(
            label="📥 Download Outlier Data as CSV",
            data=csv,
            file_name=f"outliers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.success("✅ No outliers detected in the current dataset!")
    
    st.markdown("---")
    
    # ==========================================
    # SECTION 4: STRATEGIC INSIGHTS
    # ==========================================
    st.markdown("## 🎯 Strategic Insights & Operational Strategy")
    
    # Get feature importance for strategic insights
    feature_importance_df = get_feature_importance(model, feature_cols)
    
    # Create tabs for strategic insights
    insight_tabs = st.tabs(["💰 Cost-Yield Tradeoffs", "📊 Improvement Prioritization", "🔮 What-If Simulator"])
    
    with insight_tabs[0]:
        st.markdown("### Cost-Yield Tradeoff Analysis")
        cost_yield_analysis(data, business_metrics, model, feature_cols)
    
    with insight_tabs[1]:
        st.markdown("### Improvement Area Prioritization")
        improvement_prioritization(data, business_metrics, model, feature_cols, feature_importance_df)
    
    with insight_tabs[2]:
        st.markdown("### What-If Scenario Simulator")
        what_if_simulator(data, model, feature_cols, business_metrics)
    
    st.markdown("---")
    
    # ==========================================
    # SECTION 5: RECOMMENDATIONS
    # ==========================================
    st.markdown("## 💡 Optimization Recommendations")
    
    # Generate recommendations based on analysis
    recommendations = generate_recommendations(
        data, business_metrics, model, feature_importance_df, outlier_data, anomaly_labels, feature_cols
    )
    
    for i, rec in enumerate(recommendations, 1):
        st.markdown(f"""
        <div class="recommendation-box">
            <h4>Recommendation {i}: {rec['title']}</h4>
            <p><strong>Impact:</strong> {rec['impact']}</p>
            <p><strong>Action:</strong> {rec['action']}</p>
            <p><strong>Expected Benefit:</strong> {rec['benefit']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # ==========================================
    # SECTION 5: MODEL PERFORMANCE
    # ==========================================
    with st.expander("📊 Model Performance Metrics"):
        st.markdown("### Yield Prediction Model Performance")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² Score (Test)", f"{model_metrics['r2_test']:.3f}")
            st.metric("R² Score (CV Mean)", f"{model_metrics['r2_cv_mean']:.3f}")
        with col2:
            st.metric("MAE (Test)", f"{model_metrics['mae_test']:.2f}%")
            st.metric("MAPE (Test)", f"{model_metrics['mape_test']:.2f}%")
        with col3:
            st.metric("MSE (Test)", f"{model_metrics['mse_test']:.2f}")
            st.metric("R² CV Std", f"±{model_metrics['r2_cv_std']:.3f}")
        
        st.info("""
        **Model Performance Interpretation:**
        - R² Score: Proportion of variance explained (1.0 = perfect, 0.0 = baseline)
        - MAE: Mean Absolute Error in yield percentage points
        - MAPE: Mean Absolute Percentage Error
        - CV: Cross-validation metrics for robust performance estimation
        """)


def cost_yield_analysis(
    data: pd.DataFrame,
    business_metrics: dict,
    model,
    feature_cols: list
):
    """
    Analyze cost-yield tradeoffs to identify optimal operating regions.
    
    Business Context:
        Manufacturing optimization requires balancing yield improvement
        against energy costs. This analysis identifies sweet spots where
        yield improvements justify cost increases.
    """
    st.markdown("""
    **Strategic Insight:** Understanding the relationship between yield and energy cost 
    helps identify optimal operating regions and investment priorities.
    """)
    
    # Calculate cost per yield point
    data_copy = data.copy()
    if 'energy_cost' in data_copy.columns and 'yield' in data_copy.columns:
        data_copy['cost_per_yield_point'] = data_copy['energy_cost'] / data_copy['yield']
        
        # Segment into quartiles
        yield_quartiles = data_copy['yield'].quantile([0.25, 0.5, 0.75])
        cost_quartiles = data_copy['energy_cost'].quantile([0.25, 0.5, 0.75])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Yield vs Energy Cost Relationship")
            
            # Create scatter plot with better visualization
            fig_tradeoff = px.scatter(
                data_copy,
                x='energy_cost',
                y='yield',
                color='cost_per_yield_point',
                size_max=10,
                opacity=0.6,
                color_continuous_scale='RdYlGn_r',  # Reversed: green (low cost) = good, red (high cost) = bad
                title="Cost-Yield Tradeoff Analysis",
                labels={
                    'energy_cost': 'Energy Cost per Run ($)',
                    'yield': 'Yield (%)',
                    'cost_per_yield_point': 'Cost per Yield Point ($/%)'
                },
                hover_data=['temperature', 'pressure'] if 'temperature' in data_copy.columns and 'pressure' in data_copy.columns else None
            )
            
            # Add trend line to show general relationship
            try:
                # Calculate linear trend using numpy
                x_vals = data_copy['energy_cost'].values
                y_vals = data_copy['yield'].values
                
                # Simple linear regression: y = mx + b
                # Calculate correlation coefficient
                correlation = np.corrcoef(x_vals, y_vals)[0, 1]
                
                # Calculate slope and intercept
                slope = np.polyfit(x_vals, y_vals, 1)[0]
                intercept = np.polyfit(x_vals, y_vals, 1)[1]
                
                # Create trend line
                x_trend = np.linspace(x_vals.min(), x_vals.max(), 100)
                y_trend = slope * x_trend + intercept
                
                fig_tradeoff.add_trace(
                    go.Scatter(
                        x=x_trend,
                        y=y_trend,
                        mode='lines',
                        name=f'Trend (r={correlation:.2f})',
                        line=dict(color='blue', width=2, dash='dash'),
                        showlegend=True
                    )
                )
            except Exception as e:
                pass  # Skip trend line if calculation fails
            
            fig_tradeoff.update_layout(
                height=500,
                xaxis_title="Energy Cost per Run ($)",
                yaxis_title="Yield (%)"
            )
            st.plotly_chart(fig_tradeoff, use_container_width=True)
            
            st.caption("""
            **Interpretation:** Green points indicate more efficient runs (lower cost per yield point). 
            The trend line shows the general relationship between energy cost and yield.
            """)
        
        with col2:
            st.markdown("#### Key Insights")
            
            # Calculate efficiency metrics
            avg_cost_per_yield = data_copy['cost_per_yield_point'].mean()
            high_yield_low_cost = data_copy[(data_copy['yield'] > yield_quartiles[0.75]) & 
                                            (data_copy['energy_cost'] < cost_quartiles[0.5])]
            
            st.metric(
                "Average Cost per Yield Point",
                f"${avg_cost_per_yield:.3f}",
                f"Lower is better"
            )
            
            if len(high_yield_low_cost) > 0:
                pct_optimal = (len(high_yield_low_cost) / len(data_copy)) * 100
                st.metric(
                    "Optimal Runs (High Yield, Low Cost)",
                    f"{len(high_yield_low_cost)} runs",
                    f"{pct_optimal:.1f}% of total"
                )
                
                st.info(f"""
                **Strategic Finding:** {pct_optimal:.1f}% of runs achieve high yield (>75th percentile) 
                while maintaining low energy costs (<50th percentile). These represent optimal 
                operating conditions that should be replicated.
                """)
            
            # Identify improvement opportunities
            low_yield_high_cost = data_copy[(data_copy['yield'] < yield_quartiles[0.25]) & 
                                           (data_copy['energy_cost'] > cost_quartiles[0.75])]
            if len(low_yield_high_cost) > 0:
                st.warning(f"""
                **🚨 Priority Issue:** {len(low_yield_high_cost)} runs have both low yield and high cost.
                These represent the worst-case scenarios requiring immediate attention.
                """)


def improvement_prioritization(
    data: pd.DataFrame,
    business_metrics: dict,
    model,
    feature_cols: list,
    feature_importance_df: pd.DataFrame
):
    """
    Prioritize improvement areas based on yield gain and gap to target.
    
    Business Context:
        Not all improvements are equal. This analysis helps manufacturing teams
        focus on high-impact improvements that are achievable (small gaps to target).
    """
    st.markdown("""
    **Strategic Insight:** Prioritizing improvement areas based on impact (yield gain) 
    and achievability (gap to target) maximizes operational efficiency gains.
    """)
    
    # Calculate current state metrics
    current_yield = business_metrics['average_yield']
    current_cost = business_metrics['average_energy_cost_per_run']
    
    # Analyze each feature for improvement potential
    improvement_opportunities = []
    
    for _, row in feature_importance_df.iterrows():
        feature = row['feature']
        importance = row['importance']
        
        if feature in data.columns:
            feature_mean = data[feature].mean()
            feature_std = data[feature].std()
            feature_min = data[feature].min()
            feature_max = data[feature].max()
            
            # Calculate potential improvement
            # Use top 10% of runs as target
            top_10_pct = data[feature].quantile(0.90)
            bottom_10_pct = data[feature].quantile(0.10)
            
            # Initial estimate (will be recalculated with actual data)
            potential_yield_gain = importance * 15  # Simplified estimate
            gap = abs(top_10_pct - feature_mean)
            
            improvement_opportunities.append({
                'Feature': feature.replace('_', ' ').title(),
                'Importance': importance,
                'Current Avg': feature_mean,
                'Top 10% Target': top_10_pct,
                'Gap': gap,
                'Est. Yield Gain': potential_yield_gain,
                'Priority Score': 0  # Will be calculated after yield gain is determined
            })
    
    # Calculate actual yield improvements using real data values
    # Find runs with top 10% yield to see what feature values lead to high yield
    if 'yield' in data.columns:
        high_yield_threshold = data['yield'].quantile(0.90)
        high_yield_runs = data[data['yield'] >= high_yield_threshold]
        avg_yield = float(data['yield'].mean())
        high_yield_avg = float(high_yield_runs['yield'].mean())
        
        # Calculate overall yield gain potential
        overall_yield_gain = high_yield_avg - avg_yield
    else:
        avg_yield = 0
        overall_yield_gain = 0
        high_yield_runs = pd.DataFrame()
    
    # Calculate actual yield impact for each feature improvement
    for opp in improvement_opportunities:
        # Find the original feature name from feature_cols
        feature_name = None
        feature_display = opp['Feature']
        
        # Try to match the display name back to the actual feature column name
        for feat in feature_cols:
            if feat.replace('_', ' ').title() == feature_display or feat.lower() == feature_display.lower().replace(' ', '_'):
                feature_name = feat
                break
        
        if feature_name and feature_name in data.columns and 'yield' in data.columns and len(high_yield_runs) > 0:
            current_val = opp['Current Avg']
            
            # Get the average value of this feature in high-yield runs
            target_val = float(high_yield_runs[feature_name].mean())
            opp['Top 10% Target'] = target_val  # Update target to value from high-yield runs
            
            # Find runs where this feature is around the average value
            range_val = data[feature_name].max() - data[feature_name].min()
            tolerance = range_val * 0.05 if range_val > 0 else abs(current_val) * 0.05
            
            avg_mask = (data[feature_name] >= current_val - tolerance) & (data[feature_name] <= current_val + tolerance)
            runs_at_avg = data[avg_mask]
            
            # Find runs where this feature is around the high-yield run average value
            top10_mask = (data[feature_name] >= target_val - tolerance) & (data[feature_name] <= target_val + tolerance)
            runs_at_target = data[top10_mask]
            
            # Calculate average yield for each group
            if len(runs_at_avg) > 0 and len(runs_at_target) > 0:
                yield_at_avg = runs_at_avg['yield'].mean()
                yield_at_target = runs_at_target['yield'].mean()
                
                # Calculate yield gain: (yield at target - yield at average) / average yield
                yield_difference = yield_at_target - yield_at_avg
                if avg_yield > 0:
                    yield_gain_pct = (yield_difference / avg_yield) * 100
                else:
                    yield_gain_pct = yield_difference
                
                opp['Est. Yield Gain'] = max(0, yield_gain_pct)
            elif len(runs_at_avg) > 0:
                # If not enough runs at target, use broader approach
                # Use the feature's importance to apportion the overall yield gain
                total_importance = sum([o['Importance'] for o in improvement_opportunities])
                feature_impact = opp['Importance'] / total_importance if total_importance > 0 else 0
                opp['Est. Yield Gain'] = (overall_yield_gain * feature_impact / avg_yield * 100) if avg_yield > 0 else 0
            else:
                # Fallback: use feature importance as estimate
                if range_val > 0:
                    normalized_gap = abs(target_val - current_val) / range_val
                    opp['Est. Yield Gain'] = opp['Importance'] * normalized_gap * 12
                else:
                    opp['Est. Yield Gain'] = opp['Importance'] * 5
            
            # Fix gap calculation - should show absolute gap
            opp['Gap'] = abs(target_val - current_val)
            
            # Calculate priority score based on yield gain and gap to target
            # Higher yield gain = higher priority
            # Smaller gap = easier to achieve = higher priority
            # Importance has reduced weight to allow other factors to dominate
            range_val = data[feature_name].max() - data[feature_name].min()
            
            if range_val > 0:
                # Normalize gap (0-1, where 0 = no gap, 1 = maximum gap)
                normalized_gap = opp['Gap'] / range_val
                # Inverse gap factor: smaller gap = higher factor (max 3.0, min 0.5)
                gap_factor = 3.0 - (normalized_gap * 2.5)
                gap_factor = max(0.5, min(3.0, gap_factor))
            else:
                gap_factor = 1.5
            
            # Normalize yield gain (assume 0-20% range, cap at 3.0 for more influence)
            yield_factor = min(opp['Est. Yield Gain'] / 7.0, 3.0)
            yield_factor = max(0.2, yield_factor)  # Minimum 0.2
            
            # Reduce importance weight using square root (importance^0.5)
            # This allows yield gain and gap to have more influence
            importance_weight = opp['Importance'] ** 0.5
            
            # Priority score = (importance^0.5) * yield_factor^1.5 * gap_factor^1.5
            # This prioritizes high yield gain with small gaps, reducing importance dominance
            opp['Priority Score'] = importance_weight * (yield_factor ** 1.5) * (gap_factor ** 1.5)
        else:
            # If feature matching fails, use simple calculation with reduced importance
            importance_weight = opp['Importance'] ** 0.5
            opp['Priority Score'] = importance_weight * (opp['Est. Yield Gain'] / 7.0) ** 1.5
    
    opp_df = pd.DataFrame(improvement_opportunities)
    opp_df = opp_df.sort_values('Priority Score', ascending=False)
    
    # Display prioritized table
    st.markdown("#### Prioritized Improvement Areas")
    
    # Format the dataframe for display
    display_df = opp_df[['Feature', 'Priority Score', 'Est. Yield Gain', 'Gap']].copy()
    display_df.columns = ['Improvement Area', 'Priority Score', 'Est. Yield Gain (%)', 'Gap to Target']
    
    st.dataframe(
        display_df.style.format({
            'Priority Score': '{:.3f}',
            'Est. Yield Gain (%)': '{:.1f}%',
            'Gap to Target': '{:.2f}'
        }).background_gradient(subset=['Priority Score'], cmap='RdYlGn'),
        use_container_width=True
    )
    
    st.caption("""
    **Priority Score:** Combines feature importance, estimated yield gain, and gap to target. 
    Higher scores indicate high-impact improvements that are easier to achieve (smaller gaps).
    """)
    
    # Strategic recommendations
    if len(opp_df) > 0:
        top_3 = opp_df.head(3)
        st.markdown("#### 🎯 Top 3 Strategic Priorities")
        
        for i, (_, opp) in enumerate(top_3.iterrows(), 1):
            feature_display = opp['Feature']
            current_avg = opp['Current Avg']
            target = opp['Top 10% Target']
            
            # Determine direction of optimization
            if target > current_avg:
                direction = "increase"
                gap_desc = f"increase by {opp['Gap']:.2f}"
            else:
                direction = "decrease"
                gap_desc = f"decrease by {opp['Gap']:.2f}"
            
            st.markdown(f"""
            **{i}. {feature_display}**
            - **Priority Score:** {opp['Priority Score']:.3f}
            - **Expected Yield Gain:** {opp['Est. Yield Gain']:.1f}%
            - **Current Average:** {current_avg:.2f}
            - **Target (Top 10%):** {target:.2f}
            - **Gap to Target:** {opp['Gap']:.2f}
            - **Action:** {direction.capitalize()} {feature_display.lower()} from {current_avg:.2f} to {target:.2f} ({gap_desc})
            """)


def what_if_simulator(
    data: pd.DataFrame,
    model,
    feature_cols: list,
    business_metrics: dict
):
    """
    Interactive what-if scenario simulator for process optimization.
    
    Business Context:
        Enables manufacturing teams to explore "what-if" scenarios before
        implementing changes, reducing risk and optimizing decision-making.
    """
    st.markdown("""
    **Strategic Insight:** Test process changes virtually before implementation.
    Explore how modifying key parameters affects yield and energy costs.
    """)
    
    # Get baseline values (mean/average of current data)
    baseline_values = {}
    for col in feature_cols:
        if col in data.columns:
            baseline_values[col] = float(data[col].mean())
    
    current_yield = business_metrics['average_yield']
    current_cost = business_metrics['average_energy_cost_per_run']
    
    st.markdown("#### Current Baseline")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current Average Yield", f"{current_yield:.1f}%")
    with col2:
        st.metric("Current Avg Energy Cost", f"${current_cost:.2f}/run")
    
    st.markdown("---")
    st.markdown("#### Scenario Configuration")
    
    # Create input sliders for each feature
    scenario_values = {}
    
    # Organize features into columns
    n_features = len(feature_cols)
    n_cols = min(3, n_features)
    cols = st.columns(n_cols)
    
    for idx, feature in enumerate(feature_cols):
        if feature in data.columns:
            col_idx = idx % n_cols
            with cols[col_idx]:
                feature_min = float(data[feature].min())
                feature_max = float(data[feature].max())
                feature_mean = float(data[feature].mean())
                feature_std = float(data[feature].std())
                
                # Create slider with reasonable range
                slider_min = max(feature_min, feature_mean - 3 * feature_std)
                slider_max = min(feature_max, feature_mean + 3 * feature_std)
                
                scenario_values[feature] = st.slider(
                    feature.replace('_', ' ').title(),
                    min_value=float(slider_min),
                    max_value=float(slider_max),
                    value=float(baseline_values[feature]),
                    step=float((slider_max - slider_min) / 100),
                    key=f"whatif_{feature}"
                )
    
    if st.button("🔮 Run Scenario Analysis", type="primary"):
        tolerance_factor = 0.01
        is_baseline_scenario = True
        for feat in feature_cols:
            if feat in baseline_values and feat in scenario_values:
                feat_range = data[feat].max() - data[feat].min() if feat in data.columns else abs(baseline_values[feat])
                tolerance = max(abs(baseline_values[feat] * tolerance_factor), feat_range * tolerance_factor)
                if abs(scenario_values[feat] - baseline_values[feat]) > tolerance:
                    is_baseline_scenario = False
                    break
        
        if is_baseline_scenario:
            predicted_yield = current_yield
            estimated_cost = current_cost
            contributions = {feat: 0.0 for feat in feature_cols}
        else:
            predicted_yield, contributions = predict_yield(model, scenario_values, feature_cols)
            
            from external_data import calculate_energy_consumption_with_external, calculate_energy_cost_with_pricing
            
            scenario_row = pd.DataFrame([scenario_values])
            
            for feat in feature_cols:
                if feat not in scenario_row.columns:
                    if feat in baseline_values:
                        scenario_row[feat] = baseline_values[feat]
                    elif feat in data.columns:
                        scenario_row[feat] = data[feat].mean()
            
            if 'energy_price' not in scenario_row.columns:
                if 'energy_price' in data.columns:
                    scenario_row['energy_price'] = data['energy_price'].mean()
                else:
                    scenario_row['energy_price'] = 0.10
            
            if 'ambient_temperature' not in scenario_row.columns:
                if 'ambient_temperature' in data.columns:
                    scenario_row['ambient_temperature'] = data['ambient_temperature'].mean()
            
            try:
                if 'energy_consumption' not in scenario_values:
                    scenario_row['energy_consumption'] = calculate_energy_consumption_with_external(scenario_row)
                
                if 'energy_price' in scenario_row.columns and 'energy_consumption' in scenario_row.columns:
                    scenario_row['energy_cost'] = calculate_energy_cost_with_pricing(scenario_row)
                elif 'energy_consumption' in scenario_row.columns:
                    energy_price_val = float(scenario_row['energy_price'].iloc[0]) if 'energy_price' in scenario_row.columns else 0.10
                    scenario_row['energy_cost'] = scenario_row['energy_consumption'] * energy_price_val
                else:
                    avg_energy_price = float(scenario_row['energy_price'].iloc[0]) if 'energy_price' in scenario_row.columns else 0.10
                    scenario_row['energy_consumption'] = calculate_energy_consumption_with_external(scenario_row)
                    scenario_row['energy_cost'] = scenario_row['energy_consumption'] * avg_energy_price
                
                estimated_cost = float(scenario_row['energy_cost'].iloc[0])
            except Exception as e:
                if 'temperature' in scenario_values and 'pressure' in scenario_values:
                    baseline_temp = baseline_values.get('temperature', data['temperature'].mean() if 'temperature' in data.columns else 180)
                    baseline_pressure = baseline_values.get('pressure', data['pressure'].mean() if 'pressure' in data.columns else 5)
                    
                    temp_effect = 0.5 * (scenario_values['temperature'] - baseline_temp)
                    pressure_effect = 15 * (scenario_values['pressure'] - baseline_pressure)
                    base_energy = 100
                    estimated_energy = base_energy + temp_effect + pressure_effect
                    
                    avg_energy_price = data['energy_price'].mean() if 'energy_price' in data.columns else 0.10
                    estimated_cost = estimated_energy * avg_energy_price
                else:
                    estimated_cost = current_cost
        
        st.markdown("---")
        st.markdown("#### 📊 Scenario Results")
        
        yield_change = predicted_yield - current_yield
        cost_change = estimated_cost - current_cost
        
        result_col1, result_col2, result_col3 = st.columns(3)
        
        with result_col1:
            if is_baseline_scenario:
                st.metric(
                    "Predicted Yield",
                    f"{predicted_yield:.1f}%",
                    "Identical to average"
                )
            else:
                yield_change_pct = (yield_change / current_yield) * 100 if current_yield > 0 else 0
                st.metric(
                    "Predicted Yield",
                    f"{predicted_yield:.1f}%",
                    f"{yield_change:+.1f}% ({yield_change_pct:+.1f}%)"
                )
        
        with result_col2:
            if is_baseline_scenario:
                st.metric(
                    "Estimated Energy Cost",
                    f"${estimated_cost:.2f}/run",
                    "Identical to average"
                )
            else:
                cost_change_pct = (cost_change / current_cost) * 100 if current_cost > 0 else 0
                st.metric(
                    "Estimated Energy Cost",
                    f"${estimated_cost:.2f}/run",
                    f"${cost_change:+.2f} ({cost_change_pct:+.1f}%)"
                )
        
        with result_col3:
            cost_per_yield_point = estimated_cost / predicted_yield if predicted_yield > 0 else 0
            current_cost_per_yield = current_cost / current_yield if current_yield > 0 else 0
            efficiency_change = cost_per_yield_point - current_cost_per_yield
            if is_baseline_scenario:
                st.metric(
                    "Cost per Yield Point",
                    f"${cost_per_yield_point:.3f}",
                    "Identical to average"
                )
            else:
                st.metric(
                    "Cost per Yield Point",
                    f"${cost_per_yield_point:.3f}",
                    f"${efficiency_change:+.3f}"
                )
        
        st.markdown("---")
        st.markdown("#### 💡 Strategic Interpretation")
        
        if is_baseline_scenario:
            st.info("""
            **📊 Baseline Scenario:** This configuration matches the average operating conditions.
            Results are identical to the current average performance metrics.
            """)
        elif yield_change > 0 and cost_change < 0:
            st.success(f"""
            **✅ Optimal Scenario:** This scenario improves yield by {yield_change:.1f}% while 
            reducing energy costs by ${abs(cost_change):.2f}/run. This represents an ideal 
            optimization opportunity with both yield and cost benefits.
            """)
        elif yield_change > 0 and cost_change > 0:
            cost_per_yield_gain = cost_change / yield_change if yield_change > 0 else 0
            st.info(f"""
            **⚖️ Tradeoff Scenario:** Yield improves by {yield_change:.1f}% but energy costs 
            increase by ${cost_change:.2f}/run. Cost per yield point gained: ${cost_per_yield_gain:.2f}.
            Evaluate if the yield improvement justifies the cost increase based on product value.
            """)
        elif yield_change < 0:
            st.warning(f"""
            **⚠️ Negative Impact:** This scenario would reduce yield by {abs(yield_change):.1f}%.
            Not recommended unless other factors (quality, speed) provide offsetting benefits.
            """)
        
        # Show parameter contributions
        st.markdown("#### 📈 Parameter Contributions to Yield Prediction")
        
        contrib_df = pd.DataFrame([
            {'Parameter': k.replace('_', ' ').title(), 'Contribution': v}
            for k, v in contributions.items()
        ]).sort_values('Contribution', ascending=False)
        
        fig_contrib = px.bar(
            contrib_df,
            x='Parameter',
            y='Contribution',
            title="Feature Contributions to Yield Prediction",
            color='Contribution',
            color_continuous_scale='Blues'
        )
        fig_contrib.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig_contrib, use_container_width=True)


def generate_recommendations(
    data: pd.DataFrame,
    metrics: dict,
    model,
    feature_importance: pd.DataFrame,
    outlier_data: pd.DataFrame,
    anomaly_labels: np.ndarray,
    feature_cols: list
) -> list:
    """
    Generate actionable recommendations based on data analysis.
    
    Business Context:
        Recommendations translate technical insights into actionable business
        guidance for manufacturing optimization.
        
    Args:
        data: Full dataset
        metrics: Business metrics dictionary
        model: Trained yield prediction model
        feature_importance: DataFrame with feature importance
        outlier_data: DataFrame with outlier records
        
    Returns:
        List of recommendation dictionaries
    """
    recommendations = []
    
    # Recommendation 1: Yield optimization
    avg_yield = metrics['average_yield']
    if avg_yield < 85:
        top_feature = feature_importance.iloc[0]['feature']
        recommendations.append({
            'title': 'Optimize Yield Through Process Parameter Tuning',
            'impact': 'High',
            'action': f'Focus on optimizing {top_feature.replace("_", " ")} - it has the highest impact on yield according to the model.',
            'benefit': f'Potential yield improvement of 5-10% could increase production efficiency significantly.'
        })
    
    # Recommendation 2: Energy cost reduction
    avg_energy_cost = metrics['average_energy_cost_per_run']
    if avg_energy_cost > 15:
        recommendations.append({
            'title': 'Reduce Energy Consumption',
            'impact': 'Medium',
            'action': 'Analyze high-energy runs and identify opportunities to optimize temperature, pressure, and flow rate settings.',
            'benefit': f'Potential energy cost savings of 10-15% (${avg_energy_cost * 0.12:.2f} per run average).'
        })
    
    # Recommendation 3: Outlier investigation
    outlier_percentage = (len(outlier_data) / len(data)) * 100
    if outlier_percentage > 15:
        top_outlier_feature = generate_anomaly_feature_importance(
            data, anomaly_labels, feature_cols
        )
        if len(top_outlier_feature) > 0:
            top_outlier_param = top_outlier_feature.iloc[0]['feature']
            recommendations.append({
                'title': 'Investigate Outlier Root Causes',
                'impact': 'High',
                'action': f'Focus investigation on {top_outlier_param.replace("_", " ")} - it shows the highest deviation in outlier runs.',
                'benefit': f'With {outlier_percentage:.1f}% of runs being outliers, reducing this by 50% could significantly improve overall yield and reduce waste.'
            })
    
    # Recommendation 4: Downtime reduction
    downtime_pct = metrics['downtime_percentage']
    if downtime_pct > 10:
        recommendations.append({
            'title': 'Reduce Manufacturing Downtime',
            'impact': 'High',
            'action': 'Implement predictive maintenance and process control improvements based on outlier patterns.',
            'benefit': f'Reducing downtime from {downtime_pct:.1f}% to 5% could increase production capacity by {downtime_pct - 5:.1f}%.'
        })
    
    # Recommendation 5: Process stability
    yield_std = data['yield'].std()
    if yield_std > 10:
        recommendations.append({
            'title': 'Improve Process Stability',
            'impact': 'Medium',
            'action': 'Implement tighter process control and monitoring for key parameters to reduce yield variability.',
            'benefit': 'Reduced yield variability leads to more predictable production and higher quality.'
        })
    
    # Default recommendation if none specific
    if len(recommendations) == 0:
        recommendations.append({
            'title': 'Continue Monitoring and Optimization',
            'impact': 'Low',
            'action': 'Process is performing well. Continue monitoring key metrics and fine-tune parameters for incremental improvements.',
            'benefit': 'Maintain operational excellence and identify emerging optimization opportunities.'
        })
    
    return recommendations


if __name__ == "__main__":
    main()

