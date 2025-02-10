import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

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

def show_success(message):
    """Show success message"""
    st.success(message)

def show_error(message):
    """Show error message"""
    st.error(message)

def show_warning(message):
    """Show warning message"""
    st.warning(message)