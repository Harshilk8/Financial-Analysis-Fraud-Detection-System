import pdfplumber
import tabula
import pandas as pd
import streamlit as st
import tempfile
import os

def extract_text_with_pdfplumber(pdf_path):
    """
    Extract text from PDF using pdfplumber
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        list: List of extracted text by page
    """
    text_content = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)
    except Exception as e:
        st.error(f"Error extracting text with pdfplumber: {str(e)}")
        
    return text_content

def extract_tables_with_tabula(pdf_path):
    """
    Extract tables from PDF using tabula-py
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        list: List of pandas DataFrames containing tables
    """
    try:
        # Extract all tables from the PDF
        tables = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True)
        return tables
    except Exception as e:
        st.error(f"Error extracting tables with tabula: {str(e)}")
        return []

def clean_dataframe(df):
    """
    Clean and process the extracted DataFrame
    
    Args:
        df (pandas.DataFrame): DataFrame to clean
        
    Returns:
        pandas.DataFrame: Cleaned DataFrame
    """
    # Drop completely empty columns
    df = df.dropna(axis=1, how='all')
    
    # If there are unnamed columns, try to guess better names
    renamed_cols = {}
    for col in df.columns:
        if 'Unnamed' in str(col):
            # Try to guess column names based on content
            if df[col].dtype == 'float64' or df[col].dtype == 'int64':
                if df[col].max() > 1000:
                    renamed_cols[col] = 'Amount'
                else:
                    renamed_cols[col] = 'Other'
    
    if renamed_cols:
        df = df.rename(columns=renamed_cols)
    
    # Standardize columns for our application
    if 'Date' in df.columns and 'Time' not in df.columns:
        df['Time'] = pd.to_datetime(df['Date']).astype(int) / 10**9
    
    # Ensure we have the required columns
    required_cols = ['Time', 'Amount']
    for col in required_cols:
        if col not in df.columns:
            df[col] = None
    
    return df

def convert_pdf_to_csv(pdf_file):
    """
    Convert a PDF bank statement to CSV format
    
    Args:
        pdf_file (UploadedFile): Streamlit uploaded file object
        
    Returns:
        pandas.DataFrame: DataFrame containing the extracted data
    """
    # Create a temporary file to save the uploaded PDF
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(pdf_file.getvalue())
        temp_path = temp_file.name
    
    try:
        # Extract tables
        tables = extract_tables_with_tabula(temp_path)
        
        if not tables:
            # If tabula couldn't extract tables, try pdfplumber
            st.warning("Could not extract tables with tabula, trying text extraction...")
            text_content = extract_text_with_pdfplumber(temp_path)
            
            # Process text content (simplistic approach)
            # This is just a placeholder - in real life, we would need much more sophisticated parsing
            all_lines = []
            for page_text in text_content:
                lines = page_text.split('\n')
                all_lines.extend(lines)
            
            # Create a simple DataFrame from the text
            data = []
            for line in all_lines:
                # Try to parse lines that might contain transaction info
                # This is very simplistic and likely won't work for all bank statements
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        # Try to find date and amount in the line
                        amount = None
                        date = None
                        
                        for part in parts:
                            # Check for currency symbols or patterns
                            if '$' in part or '€' in part or '£' in part:
                                amount = float(part.replace('$', '').replace('€', '').replace('£', '').replace(',', ''))
                            
                            # Simple date pattern check (very basic)
                            if '/' in part or '-' in part:
                                date = part
                        
                        if amount is not None and date is not None:
                            data.append({'Date': date, 'Amount': amount})
                    except:
                        pass
            
            if data:
                df = pd.DataFrame(data)
                df = clean_dataframe(df)
                return df
            else:
                st.error("Could not extract transaction data from the PDF text.")
                return None
        
        # If we have multiple tables, combine them
        if len(tables) > 1:
            st.info(f"Found {len(tables)} tables in the PDF. Attempting to combine them.")
            
            # Find the table that looks most like a transaction list
            main_table_idx = 0
            max_rows = 0
            
            for i, table in enumerate(tables):
                if len(table) > max_rows:
                    max_rows = len(table)
                    main_table_idx = i
            
            main_df = tables[main_table_idx]
            main_df = clean_dataframe(main_df)
            return main_df
        else:
            df = tables[0]
            df = clean_dataframe(df)
            return df
            
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return None
    finally:
        # Clean up the temporary file
        os.unlink(temp_path)

def display_extracted_data(df):
    """
    Display extracted data and allow users to adjust it
    
    Args:
        df (pandas.DataFrame): DataFrame to display
        
    Returns:
        pandas.DataFrame: Potentially modified DataFrame
    """
    st.subheader("Extracted Transaction Data")
    st.dataframe(df)
    
    st.write("If the data doesn't look correct, you may need to manually adjust it.")
    
    # Allow column mapping
    st.subheader("Map Columns")
    
    col_map = {}
    
    # Create column mapping UI
    time_col = st.selectbox(
        "Select the column containing transaction date/time:",
        options=df.columns,
        index=list(df.columns).index('Time') if 'Time' in df.columns else 0
    )
    
    amount_col = st.selectbox(
        "Select the column containing transaction amount:",
        options=df.columns,
        index=list(df.columns).index('Amount') if 'Amount' in df.columns else 0
    )
    
    # If user chooses different columns than default
    if time_col != 'Time':
        col_map['Time'] = time_col
    
    if amount_col != 'Amount':
        col_map['Amount'] = amount_col
    
    # Apply the mapping if needed
    if col_map:
        inv_map = {v: k for k, v in col_map.items()}
        df = df.rename(columns=inv_map)
    
    # Ensure Time is in the right format
    if df['Time'].dtype != 'float64':
        try:
            df['Time'] = pd.to_datetime(df['Time']).astype(int) / 10**9
        except:
            st.warning("Could not convert Time column to the correct format. Using default values.")
            df['Time'] = range(len(df))
    
    # Ensure Amount is in the right format
    if df['Amount'].dtype != 'float64':
        try:
            df['Amount'] = df['Amount'].astype(float)
        except:
            st.warning("Could not convert Amount column to the correct format. Using default values.")
            df['Amount'] = 0.0
    
    return df