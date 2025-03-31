import pdfplumber
import tabula
import pandas as pd
import streamlit as st
import tempfile
import os
import re
import numpy as np
from datetime import datetime

def extract_text_with_pdfplumber(pdf_path):
    """
    Extract text and tables from PDF using pdfplumber
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        tuple: (text_content, tables)
    """
    text_content = []
    all_tables = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                # Extract text
                text = page.extract_text()
                if text:
                    text_content.append(text)
                
                # Try to extract tables with pdfplumber as well
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        # Convert table to pandas DataFrame
                        if table and len(table) > 1:  # Check for header and at least one row
                            headers = table[0]
                            data = table[1:]
                            # Create DataFrame with extracted data
                            df = pd.DataFrame(data, columns=headers)
                            all_tables.append(df)
    except Exception as e:
        st.error(f"Error extracting with pdfplumber: {str(e)}")
        
    return text_content, all_tables

def extract_tables_with_tabula(pdf_path):
    """
    Extract tables from PDF using tabula-py
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        list: List of pandas DataFrames containing tables
    """
    try:
        # Using lattice=True helps with extracting tables with visible borders
        tables_lattice = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True, lattice=True)
        
        # Using stream=True helps with extracting tables without visible borders
        tables_stream = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True, stream=True)
        
        # Try different areas of the pages - bank statements often have tables in specific regions
        tables_area = tabula.read_pdf(
            pdf_path, 
            pages='all', 
            multiple_tables=True, 
            area=[10, 10, 95, 95],  # Try to find tables in the center-ish of the page
            relative_area=True      # Use percentage of the page
        )
        
        # Combine all extracted tables
        all_tables = tables_lattice + tables_stream + tables_area
        
        # Remove empty tables
        all_tables = [table for table in all_tables if not table.empty]
        
        # Sort tables by number of rows (most likely the transaction table has the most rows)
        all_tables.sort(key=lambda x: len(x), reverse=True)
        
        return all_tables
    except Exception as e:
        st.error(f"Error extracting tables with tabula: {str(e)}")
        return []

def identify_date_columns(df):
    """
    Identify columns that contain date information
    
    Args:
        df (pandas.DataFrame): DataFrame to analyze
        
    Returns:
        list: List of column names that likely contain dates
    """
    date_cols = []
    date_patterns = [
        r'\d{1,2}/\d{1,2}/\d{2,4}',  # MM/DD/YYYY or DD/MM/YYYY
        r'\d{1,2}-\d{1,2}-\d{2,4}',  # MM-DD-YYYY or DD-MM-YYYY
        r'\d{4}-\d{1,2}-\d{1,2}',    # YYYY-MM-DD
        r'\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}'  # DD Month YYYY or Month DD YYYY
    ]
    
    for col in df.columns:
        # Skip if column is not string type
        if df[col].dtype != 'object':
            continue
            
        # Count date pattern matches in the column
        matches = 0
        for pattern in date_patterns:
            for value in df[col].dropna():
                if re.search(pattern, str(value)):
                    matches += 1
                    break  # One match in this row is enough
        
        # If more than 50% of non-null values match a date pattern, mark as date column
        if matches > df[col].count() * 0.2:  # 20% threshold
            date_cols.append(col)
            
    return date_cols

def identify_amount_columns(df):
    """
    Identify columns that contain monetary amounts
    
    Args:
        df (pandas.DataFrame): DataFrame to analyze
        
    Returns:
        list: List of column names that likely contain amounts
    """
    amount_cols = []
    amount_patterns = [
        r'[\$€£¥]\s*\d+[,\d]*\.\d+',  # Currency symbol followed by number with decimal
        r'\d+[,\d]*\.\d+\s*[\$€£¥]',  # Number with decimal followed by currency symbol
        r'[\-\+]?\d+[,\d]*\.\d{2}'    # Positive or negative number with 2 decimal places
    ]
    
    for col in df.columns:
        # If column is numeric, it might be an amount
        if pd.api.types.is_numeric_dtype(df[col]):
            # Check if values have 2 decimal places which is common for currency
            decimal_count = df[col].astype(str).str.extract(r'\.(\d+)')[0].str.len().mean()
            if 1.5 < decimal_count < 2.5:  # Around 2 decimal places
                amount_cols.append(col)
            continue
            
        # For string columns, check for currency patterns
        if df[col].dtype == 'object':
            matches = 0
            for pattern in amount_patterns:
                for value in df[col].dropna():
                    if re.search(pattern, str(value)):
                        matches += 1
                        break  # One match in this row is enough
            
            # If more than 30% of non-null values match an amount pattern, mark as amount column
            if matches > df[col].count() * 0.3:  # 30% threshold
                amount_cols.append(col)
    
    # Sort by how likely it is to be an amount column
    # More negative values typically indicates an expense (debit) column
    column_scores = {}
    for col in amount_cols:
        try:
            # Convert to numeric, handling currency symbols and commas
            values = pd.to_numeric(
                df[col].astype(str)
                .str.replace(r'[\$€£¥,]', '', regex=True)
                .str.replace(r'[^-+.0-9]', '', regex=True), 
                errors='coerce'
            )
            # Calculate score based on number of negative values and presence of decimals
            neg_ratio = (values < 0).mean() if not values.isna().all() else 0
            has_decimals = values.astype(str).str.contains(r'\.').mean() if not values.isna().all() else 0
            column_scores[col] = neg_ratio * 2 + has_decimals
        except:
            column_scores[col] = 0
    
    # Sort amount columns by score (higher score = more likely to be transaction amount)
    amount_cols = sorted(amount_cols, key=lambda x: column_scores.get(x, 0), reverse=True)
    
    return amount_cols

def identify_description_columns(df):
    """
    Identify columns that likely contain transaction descriptions
    
    Args:
        df (pandas.DataFrame): DataFrame to analyze
        
    Returns:
        list: List of column names that likely contain descriptions
    """
    desc_cols = []
    
    for col in df.columns:
        # Skip non-string columns
        if df[col].dtype != 'object':
            continue
        
        # Check average string length
        avg_length = df[col].astype(str).str.len().mean()
        
        # Check word count
        avg_word_count = df[col].astype(str).str.split().str.len().mean()
        
        # Descriptions typically have longer text and multiple words
        if avg_length > 15 and avg_word_count > 2:
            desc_cols.append((col, avg_length))
    
    # Sort by average length (longer = more likely to be description)
    desc_cols.sort(key=lambda x: x[1], reverse=True)
    
    return [col for col, _ in desc_cols]

def parse_amount_string(amount_str):
    """
    Parse amount string to float, handling different formats
    
    Args:
        amount_str (str): String containing an amount
        
    Returns:
        float: Parsed amount
    """
    if pd.isna(amount_str) or amount_str is None:
        return 0.0
        
    amount_str = str(amount_str).strip()
    
    # Remove currency symbols and spaces
    amount_str = re.sub(r'[\$€£¥\s,]', '', amount_str)
    
    # Handle parentheses indicating negative numbers - (100.00) → -100.00
    if amount_str.startswith('(') and amount_str.endswith(')'):
        amount_str = '-' + amount_str[1:-1]
    
    # Handle CR/DR indicators
    if amount_str.upper().endswith('DR'):
        amount_str = '-' + amount_str[:-2]
    elif amount_str.upper().endswith('CR'):
        amount_str = amount_str[:-2]
    
    # Try to extract just the numbers and decimal point
    amount_match = re.search(r'([-+]?\d*\.?\d+)', amount_str)
    if amount_match:
        amount_str = amount_match.group(1)
    
    try:
        return float(amount_str)
    except ValueError:
        return 0.0

def parse_date_string(date_str, try_formats=None):
    """
    Parse date string to datetime, handling different formats
    
    Args:
        date_str (str): String containing a date
        try_formats (list): List of formats to try
        
    Returns:
        datetime: Parsed date
    """
    if pd.isna(date_str) or date_str is None:
        return pd.NaT
    
    date_str = str(date_str).strip()
    
    # Default formats to try
    if try_formats is None:
        try_formats = [
            '%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d',  # Slash formats
            '%m-%d-%Y', '%d-%m-%Y', '%Y-%m-%d',  # Dash formats
            '%b %d, %Y', '%B %d, %Y',            # Month name formats
            '%d %b %Y', '%d %B %Y',              # Day first formats
            '%m/%d/%y', '%d/%m/%y',              # Two-digit year formats
            '%Y%m%d',                            # Compact format
        ]
    
    # Try each format
    for fmt in try_formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    
    # If direct parsing fails, try to extract a date pattern
    date_patterns = [
        r'(\d{1,2}/\d{1,2}/\d{2,4})',  # MM/DD/YYYY or DD/MM/YYYY
        r'(\d{1,2}-\d{1,2}-\d{2,4})',  # MM-DD-YYYY or DD-MM-YYYY
        r'(\d{4}-\d{1,2}-\d{1,2})',    # YYYY-MM-DD
        r'(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})'  # DD Month YYYY or Month DD YYYY
    ]
    
    for pattern in date_patterns:
        match = re.search(pattern, date_str)
        if match:
            return parse_date_string(match.group(1), try_formats)
    
    return pd.NaT

def clean_dataframe(df):
    """
    Clean and process the extracted DataFrame
    
    Args:
        df (pandas.DataFrame): DataFrame to clean
        
    Returns:
        pandas.DataFrame: Cleaned DataFrame
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Drop completely empty columns and rows
    df = df.dropna(axis=1, how='all')
    df = df.dropna(axis=0, how='all')
    
    # Identify date, amount, and description columns
    date_cols = identify_date_columns(df)
    amount_cols = identify_amount_columns(df)
    desc_cols = identify_description_columns(df)
    
    # Create a new DataFrame with standardized columns
    transactions = pd.DataFrame()
    
    # Process Date/Time column
    if date_cols:
        date_col = date_cols[0]  # Use the first identified date column
        transactions['Date'] = df[date_col].apply(parse_date_string)
        transactions['Time'] = transactions['Date'].astype(np.int64) // 10**9  # Convert to Unix timestamp
    else:
        # If no date column found, create a default
        st.warning("No date column identified. Using current date.")
        transactions['Date'] = pd.to_datetime('today')
        transactions['Time'] = transactions['Date'].astype(np.int64) // 10**9
    
    # Process Amount column
    if amount_cols:
        # Use the first identified amount column
        amount_col = amount_cols[0]
        transactions['Amount'] = df[amount_col].apply(parse_amount_string)
    else:
        # If no amount columns found, try to find numeric columns
        numeric_cols = df.select_dtypes(include=['number']).columns
        if not numeric_cols.empty:
            transactions['Amount'] = df[numeric_cols[0]]
        else:
            st.warning("No amount column identified. Using zeros.")
            transactions['Amount'] = 0.0
    
    # Process Description column
    if desc_cols:
        # Use the first identified description column
        desc_col = desc_cols[0]
        transactions['Description'] = df[desc_col]
    elif len(df.columns) > 2:
        # If no description column identified but we have other columns, use the first non-date, non-amount column
        other_cols = [col for col in df.columns if col not in date_cols + amount_cols]
        if other_cols:
            transactions['Description'] = df[other_cols[0]]
    else:
        transactions['Description'] = "Transaction"
    
    # Add additional columns from source if they exist and might be useful
    if 'Balance' in df.columns:
        transactions['Balance'] = df['Balance'].apply(parse_amount_string)
    
    if 'Type' in df.columns:
        transactions['Type'] = df['Type']
        
    if 'Category' in df.columns:
        transactions['Category'] = df['Category']
    
    return transactions

def analyze_pdf_structure(pdf_path):
    """
    Analyze the structure of the PDF to determine the best extraction method
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        dict: Analysis results with extraction strategy
    """
    result = {
        'has_tables': False,
        'has_text': False,
        'recommended_method': 'unknown',
        'page_count': 0
    }
    
    try:
        # Check if tabula can detect tables
        tables = tabula.read_pdf(pdf_path, pages='1', multiple_tables=True)
        result['has_tables'] = len(tables) > 0 and any(not table.empty for table in tables)
        
        # Check if pdfplumber can extract text
        with pdfplumber.open(pdf_path) as pdf:
            result['page_count'] = len(pdf.pages)
            first_page_text = pdf.pages[0].extract_text() if pdf.pages else ""
            result['has_text'] = bool(first_page_text)
            
            # Count potential table rows by looking for common transaction indicators
            transaction_indicators = [
                r'\d{1,2}/\d{1,2}',  # Date pattern like MM/DD or DD/MM
                r'\$\d+\.\d{2}',     # Dollar amount
                r'€\d+\.\d{2}',      # Euro amount
                r'£\d+\.\d{2}',      # Pound amount
                r'DEPOSIT',           # Common transaction words
                r'WITHDRAWAL',
                r'PURCHASE',
                r'PAYMENT'
            ]
            
            indicator_matches = 0
            for line in first_page_text.split('\n'):
                for indicator in transaction_indicators:
                    if re.search(indicator, line):
                        indicator_matches += 1
                        break
            
            result['transaction_indicator_count'] = indicator_matches
        
        # Determine recommended extraction method
        if result['has_tables']:
            result['recommended_method'] = 'tabula'
        elif result['has_text'] and result['transaction_indicator_count'] > 3:
            result['recommended_method'] = 'pdfplumber_text'
        elif result['has_text']:
            result['recommended_method'] = 'hybrid'
        else:
            result['recommended_method'] = 'ocr'  # Not implemented but could be added
            
    except Exception as e:
        st.error(f"Error analyzing PDF structure: {str(e)}")
        
    return result

def extract_transactions_from_text(text_content):
    """
    Extract transaction data from plain text using pattern matching
    
    Args:
        text_content (list): List of text content from each page
        
    Returns:
        pandas.DataFrame: DataFrame containing the extracted transactions
    """
    transactions = []
    
    # Common patterns for dates and amounts
    date_pattern = r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
    amount_pattern = r'([-+$€£]?\s?\d{1,3}(?:,\d{3})*\.\d{2})'
    
    # Process each page
    for page_text in text_content:
        lines = page_text.split('\n')
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # Skip short lines as they're unlikely to be transactions
            if len(line) < 10:
                continue
                
            # Look for date and amount in the same line
            date_match = re.search(date_pattern, line)
            amount_match = re.search(amount_pattern, line)
            
            if date_match and amount_match:
                date_str = date_match.group(1)
                amount_str = amount_match.group(1)
                
                # Extract description (everything between date and amount or after date if ambiguous)
                date_end = date_match.end()
                amount_start = amount_match.start()
                
                if date_end < amount_start:
                    description = line[date_end:amount_start].strip()
                else:
                    # If amount comes before date (unusual), use rest of line
                    description = line[date_end:].strip()
                    if not description:  # If empty, try to use next line
                        if i+1 < len(lines):
                            description = lines[i+1].strip()
                
                # Clean up description
                description = re.sub(r'\s+', ' ', description)
                
                # Add to transactions
                transactions.append({
                    'Date': parse_date_string(date_str),
                    'Amount': parse_amount_string(amount_str),
                    'Description': description
                })
    
    if transactions:
        df = pd.DataFrame(transactions)
        df['Time'] = df['Date'].astype(np.int64) // 10**9  # Convert to Unix timestamp
        return df
    else:
        return None

def convert_pdf_to_csv(pdf_file):
    """
    Convert a PDF bank statement to CSV format using multiple strategies
    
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
        # Analyze PDF structure to determine best extraction method
        st.info("Analyzing PDF structure...")
        pdf_analysis = analyze_pdf_structure(temp_path)
        
        st.info(f"PDF has {pdf_analysis['page_count']} pages. " +
                f"Contains tables: {'Yes' if pdf_analysis['has_tables'] else 'No'}. " +
                f"Contains text: {'Yes' if pdf_analysis['has_text'] else 'No'}. " +
                f"Recommended extraction method: {pdf_analysis['recommended_method']}.")
        
        # Extract data using the recommended method
        if pdf_analysis['recommended_method'] == 'tabula':
            st.info("Extracting tables from PDF...")
            tables = extract_tables_with_tabula(temp_path)
            
            if tables:
                # If multiple tables were found, show user and let them choose
                if len(tables) > 1:
                    st.success(f"Found {len(tables)} tables in the PDF.")
                    
                    # Combine all tables that are likely to be transaction tables
                    processed_tables = []
                    for table in tables:
                        if len(table) > 3:  # Skip very small tables
                            processed_table = clean_dataframe(table)
                            if not processed_table.empty:
                                processed_tables.append(processed_table)
                    
                    if processed_tables:
                        # Combine all processed tables
                        combined_df = pd.concat(processed_tables)
                        return combined_df
                    else:
                        st.warning("No usable transaction tables found after processing.")
                else:
                    # Just one table found, process it
                    df = clean_dataframe(tables[0])
                    return df
        
        # If tabula didn't work or wasn't recommended, try pdfplumber
        st.info("Extracting text and tables with pdfplumber...")
        text_content, plumber_tables = extract_text_with_pdfplumber(temp_path)
        
        # Process pdfplumber tables if found
        if plumber_tables:
            st.success(f"Found {len(plumber_tables)} tables with pdfplumber.")
            
            processed_tables = []
            for table in plumber_tables:
                if len(table) > 3:  # Skip very small tables
                    processed_table = clean_dataframe(table)
                    if not processed_table.empty and 'Time' in processed_table.columns:
                        processed_tables.append(processed_table)
            
            if processed_tables:
                # Combine all processed tables
                combined_df = pd.concat(processed_tables)
                return combined_df
        
        # If no tables found or processing failed, try text-based extraction
        if text_content:
            st.info("Attempting to extract transactions from text...")
            df = extract_transactions_from_text(text_content)
            if df is not None and not df.empty:
                st.success("Successfully extracted transactions from text content.")
                return df
        
        # If all methods failed, create a minimal DataFrame for manual entry
        st.warning("Automated extraction methods didn't find transaction data. Creating blank template.")
        return pd.DataFrame({
            'Date': [pd.to_datetime('today')],
            'Time': [pd.to_datetime('today').timestamp()],
            'Amount': [0.0],
            'Description': ['Enter transaction details manually']
        })
            
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        # Return a minimal DataFrame as fallback
        return pd.DataFrame({
            'Date': [pd.to_datetime('today')],
            'Time': [pd.to_datetime('today').timestamp()],
            'Amount': [0.0],
            'Description': ['Error processing PDF']
        })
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
    
    # Show a sample of the data
    st.dataframe(df)
    
    st.write("If the data doesn't look correct, you can adjust it below.")
    
    # Create tabs for different adjustment options
    adjustment_tabs = st.tabs(["Column Mapping", "Edit Transactions", "Add Transaction"])
    
    with adjustment_tabs[0]:
        st.subheader("Map Columns")
        
        # Show available columns
        st.write("Available columns: " + ", ".join(df.columns))
        
        col_map = {}
        
        # Create column mapping UI
        col1, col2 = st.columns(2)
        
        with col1:
            # Date/Time mapping
            if 'Date' in df.columns:
                st.write("✅ Date column found")
                time_col = 'Date'
            else:
                time_col = st.selectbox(
                    "Select the column containing dates:",
                    options=df.columns,
                    index=list(df.columns).index('Time') if 'Time' in df.columns else 0
                )
                if time_col != 'Time':
                    col_map['Date'] = time_col
            
        with col2:
            # Amount mapping
            if 'Amount' in df.columns:
                st.write("✅ Amount column found")
                amount_col = 'Amount'
            else:
                amount_col = st.selectbox(
                    "Select the column containing transaction amounts:",
                    options=df.columns,
                    index=list(df.columns).index('Amount') if 'Amount' in df.columns else 0
                )
                if amount_col != 'Amount':
                    col_map['Amount'] = amount_col
        
        # Description mapping
        if 'Description' not in df.columns and len(df.columns) > 2:
            desc_options = [col for col in df.columns if col not in [time_col, amount_col]]
            if desc_options:
                desc_col = st.selectbox(
                    "Select the column containing transaction descriptions:",
                    options=desc_options
                )
                col_map['Description'] = desc_col
        
        # Apply column mappings if needed
        if col_map:
            if st.button("Apply Column Mapping"):
                # Create a new DataFrame with mapped columns
                mapped_df = df.copy()
                
                for new_col, old_col in col_map.items():
                    if old_col in df.columns:
                        mapped_df[new_col] = df[old_col]
                
                # Ensure Time column exists
                if 'Date' in mapped_df.columns and 'Time' not in mapped_df.columns:
                    mapped_df['Time'] = pd.to_datetime(mapped_df['Date']).astype(np.int64) // 10**9
                
                df = mapped_df
                st.success("Column mapping applied!")
                st.dataframe(df)
    
    with adjustment_tabs[1]:
        st.subheader("Edit Transactions")
        
        # Allow for filtering or deleting rows
        if st.checkbox("Enable row filtering/deletion"):
            min_amount = float(df['Amount'].min()) if 'Amount' in df.columns else 0
            max_amount = float(df['Amount'].max()) if 'Amount' in df.columns else 100
            
            # Add filters
            amount_range = st.slider(
                "Filter by amount range:",
                min_value=min_amount,
                max_value=max_amount,
                value=(min_amount, max_amount)
            )
            
            # Apply filters
            filtered_df = df
            if 'Amount' in df.columns:
                filtered_df = filtered_df[
                    (filtered_df['Amount'] >= amount_range[0]) &
                    (filtered_df['Amount'] <= amount_range[1])
                ]
            
            # Show filtered data
            st.write(f"Showing {len(filtered_df)} of {len(df)} transactions")
            st.dataframe(filtered_df)
            
            # Delete filtered rows
            if st.button("Delete filtered transactions"):
                # Get indices to delete
                indices_to_delete = filtered_df.index
                df = df.drop(indices_to_delete).reset_index(drop=True)
                st.success(f"Deleted {len(indices_to_delete)} transactions")
                st.dataframe(df)
    
    with adjustment_tabs[2]:
        st.subheader("Add Transaction")
        
        # Add a new transaction manually
        with st.form("add_transaction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                new_date = st.date_input("Date", value=pd.to_datetime('today'))
            
            with col2:
                new_amount = st.number_input("Amount", format="%.2f")
            
            new_description = st.text_input("Description")
            
            submit_button = st.form_submit_button("Add Transaction")
            if submit_button:
                new_row = {
                    'Date': pd.to_datetime(new_date),
                    'Time': pd.to_datetime(new_date).timestamp(),
                    'Amount': new_amount,
                    'Description': new_description
                }
                
                # Add any additional columns from original df with empty values
                for col in df.columns:
                    if col not in new_row:
                        new_row[col] = None
                
                # Append the new row
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                st.success("Transaction added!")
                st.dataframe(df)
    
    # Final data format check
    if 'Time' not in df.columns and 'Date' in df.columns:
        df['Time'] = pd.to_datetime(df['Date']).astype(np.int64) // 10**9
    
    if 'Amount' not in df.columns:
        st.error("Amount column is required. Please map or add it.")
        df['Amount'] = 0.0
    
    # Convert columns to the right types
    if 'Time' in df.columns and df['Time'].dtype != 'float64':
        try:
            df['Time'] = pd.to_numeric(df['Time'], errors='coerce')
        except:
            st.warning("Could not convert Time to numeric format. Using timestamps.")
            df['Time'] = range(len(df))
    
    if 'Amount' in df.columns and df['Amount'].dtype != 'float64':
        try:
            df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
        except:
            st.warning("Could not convert Amount to numeric format. Using zeros.")
            df['Amount'] = 0.0
    
    st.subheader("Final Data for Analysis")
    st.dataframe(df[['Time', 'Amount']])
    
    # Export to CSV option
    if st.button("Export raw data to CSV"):
        csv = df.to_csv(index=False)
        st.download_button(
            "Download CSV",
            data=csv,
            file_name="extracted_transactions.csv",
            mime="text/csv"
        )
    
    return df