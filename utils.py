import streamlit as st
import pandas as pd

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

def show_success(message):
    """Show success message"""
    st.success(message)

def show_error(message):
    """Show error message"""
    st.error(message)
