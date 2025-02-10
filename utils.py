import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json
from datetime import datetime
import plotly.io as pio

def load_and_validate_csv(file):
    """Load and validate CSV file"""
    try:
        df = pd.read_csv(file)

        # Check required columns
        required_columns = {'Time', 'Amount'}
        if not required_columns.issubset(df.columns):
            raise ValueError("CSV must contain 'Time' and 'Amount' columns")

        # Basic data cleaning
        df = df.dropna(subset=['Time', 'Amount'])

        # Convert types
        df['Time'] = pd.to_numeric(df['Time'], errors='coerce')
        df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')

        return df

    except Exception as e:
        raise ValueError(f"Error processing CSV file: {str(e)}")

def load_training_data(file_paths):
    """Load and combine multiple CSV files for training"""
    dfs = []
    for file_path in file_paths:
        try:
            df = pd.read_csv(file_path)
            dfs.append(df)
        except Exception as e:
            st.error(f"Error loading {file_path}: {str(e)}")
            continue

    if not dfs:
        return None

    # Combine all dataframes
    combined_df = pd.concat(dfs, ignore_index=True)

    # Basic preprocessing
    combined_df = combined_df.dropna()

    return combined_df

def evaluate_model(y_true, y_pred, y_prob=None):
    """Evaluate model performance"""
    report = classification_report(y_true, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_true, y_pred)

    metrics = {
        'accuracy': report['accuracy'],
        'precision': report['1']['precision'],
        'recall': report['1']['recall'],
        'f1': report['1']['f1-score'],
        'confusion_matrix': conf_matrix
    }

    return metrics

def generate_analysis_report(transaction_data, fraud_predictions, username):
    """Generate a comprehensive analysis report"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Basic statistics
    total_transactions = len(transaction_data)
    fraud_count = sum(fraud_predictions > 0.5)
    fraud_percentage = (fraud_count / total_transactions) * 100

    # Prepare report data
    report_data = {
        'report_info': {
            'username': username,
            'generated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_transactions': total_transactions,
            'fraud_count': int(fraud_count),
            'fraud_percentage': round(fraud_percentage, 2)
        },
        'transactions': []
    }

    # Add transaction details
    for idx, (_, row) in enumerate(transaction_data.iterrows()):
        report_data['transactions'].append({
            'time': float(row['Time']),
            'amount': float(row['Amount']),
            'fraud_probability': float(fraud_predictions[idx]),
            'is_fraud': bool(fraud_predictions[idx] > 0.5)
        })

    return report_data, f"fraud_analysis_{timestamp}.json"

def generate_model_performance_report(metrics, feature_importance):
    """Generate a report of model performance metrics"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_data = {
        'generated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model_metrics': {
            'accuracy': round(metrics['accuracy'] * 100, 2),
            'precision': round(metrics['precision'] * 100, 2),
            'recall': round(metrics['recall'] * 100, 2),
            'f1_score': round(metrics['f1'] * 100, 2)
        },
        'feature_importance': {
            str(feature): float(importance)
            for feature, importance in feature_importance.items()
        },
        'confusion_matrix': metrics['confusion_matrix'].tolist()
    }

    return report_data, f"model_performance_{timestamp}.json"

def show_success(message):
    """Show success message"""
    st.success(message)

def show_error(message):
    """Show error message"""
    st.error(message)

def show_warning(message):
    """Show warning message"""
    st.warning(message)