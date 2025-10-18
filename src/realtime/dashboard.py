"""
Real-time monitoring dashboard using Streamlit.
"""

import streamlit as st
import json
import time
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import time
import json
from datetime import datetime, timedelta

from src.realtime.inference_engine import RealTimeInferenceEngine

def create_gauge_chart(value, title, min_val, max_val, threshold=None):
    """Create a gauge chart for displaying metrics."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [min_val, max_val*0.6], 'color': "lightgray"},
                {'range': [max_val*0.6, max_val*0.8], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': threshold if threshold else max_val
            }
        }
    ))
    
    return fig

def create_line_chart(data, title):
    """Create a line chart for time series data."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=data,
        mode='lines',
        name=title
    ))
    fig.update_layout(title=title)
    
    return fig

def main():
    """Run the dashboard."""
    # Set page config
    st.set_page_config(
        page_title='Anomaly Detection Dashboard',
        page_icon='🔍',
        layout='wide'
    )
    
    st.title('Turbofan Engine Monitoring')
    
    # Sidebar settings
    st.sidebar.header('Settings')
    refresh_interval = st.sidebar.slider(
        'Refresh interval (seconds)',
        min_value=1,
        max_value=60,
        value=5
    )
    
    anomaly_threshold = st.sidebar.slider(
        'Anomaly threshold (z-score)',
        min_value=1.0,
        max_value=5.0,
        value=2.0
    )
    
    # Create placeholders for visualizations
    status_placeholder = st.empty()
    chart_placeholder = st.empty()
    
    # Monitor the results file
    while True:
        try:
            with open('data/results/latest.json', 'r') as f:
                data = json.load(f)
            
            # Update status
            if data['is_anomaly']:
                status_placeholder.error('⚠️ ANOMALY DETECTED!')
            else:
                status_placeholder.success('✅ Normal Operation')
            
            # Create metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric('Anomaly Score', f"{data['score']:.4f}")
            with col2:
                st.metric('Threshold', f"{data['threshold']:.4f}")
            with col3:
                st.metric('Status', 'Anomaly' if data['is_anomaly'] else 'Normal')
            
        except FileNotFoundError:
            st.warning('Waiting for data...')
        except json.JSONDecodeError:
            st.warning('Invalid data format...')
        except KeyboardInterrupt:
            break
        
        time.sleep(refresh_interval)
    
    # Sidebar controls
    st.sidebar.header("Controls")
    update_interval = st.sidebar.slider(
        "Update Interval (seconds)",
        min_value=1,
        max_value=10,
        value=2
    )
    
    alert_threshold = st.sidebar.slider(
        "Alert Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.8
    )
    st.session_state.detector.alert_threshold = alert_threshold
    
    # Main dashboard
    col1, col2 = st.columns(2)
    
    # Metrics
    with col1:
        st.subheader("Current Status")
        status = st.session_state.detector.get_status()
        
        if status['current_rul'] is not None:
            st.metric(
                "Remaining Useful Life",
                f"{status['current_rul']:.2f} cycles"
            )
            
            # Gauge chart for RUL
            fig_rul = create_gauge_chart(
                value=status['current_rul'],
                title="RUL Gauge",
                min_val=0,
                max_val=200,
                threshold=50
            )
            st.plotly_chart(fig_rul)
    
    with col2:
        st.subheader("Anomaly Detection")
        if status['anomaly_threshold'] is not None:
            st.metric(
                "Anomaly Threshold",
                f"{status['anomaly_threshold']:.2f}"
            )
            st.metric(
                "Total Alerts",
                status['total_alerts']
            )
    
    # Charts
    st.subheader("RUL Prediction History")
    if len(st.session_state.detector.prediction_history) > 0:
        fig_predictions = create_line_chart(
            st.session_state.detector.prediction_history[-100:],
            "RUL Predictions"
        )
        st.plotly_chart(fig_predictions)
    
    # Recent alerts
    st.subheader("Recent Alerts")
    if status['recent_alerts']:
        alerts_df = pd.DataFrame(status['recent_alerts'])
        st.table(alerts_df)
    
    # Simulated data stream
    if st.button("Start Monitoring"):
        while True:
            # Simulate sensor readings
            sensor_data = {
                'op_setting_1': np.random.normal(20, 2),
                'op_setting_2': np.random.normal(0.5, 0.1),
                'op_setting_3': np.random.normal(40, 5)
            }
            for i in range(1, 22):
                sensor_data[f'sensor_{i}'] = np.random.normal(0, 1)
            
            # Update detector
            st.session_state.detector.update_sequence(sensor_data)
            rul, is_anomaly, anomaly_score = st.session_state.detector.predict()
            
            if is_anomaly:
                st.error(f"⚠️ Anomaly detected! Score: {anomaly_score:.2f}")
            
            # Update dashboard
            status = st.session_state.detector.get_status()
            
            # Rerun to update display
            time.sleep(update_interval)
            st.experimental_rerun()

if __name__ == "__main__":
    main()