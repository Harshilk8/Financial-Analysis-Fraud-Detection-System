import os
import re
import io
import tempfile
from datetime import datetime
import numpy as np
import pandas as pd
import pdfplumber
import streamlit as st

def extract_transactions_simple(pdf_path):
    """
    Extract transactions from a bank statement PDF using a line-by-line approach.
    This simpler approach focuses on finding date patterns and numbers in each line.
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        pandas.DataFrame: DataFrame with transactions
    """
    transactions = []
    
    # Define patterns
    date_pattern = r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
    amount_pattern = r'([-+]?\$?\s?\d{1,3}(?:,\d{3})*\.\d{2})'
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            # Process each page
            for page_num, page in enumerate(pdf.pages):
                # Extract text
                text = page.extract_text()
                if not text:
                    continue
                
                # Split into lines
                lines = text.split('\n')
                
                # Track potential transaction rows
                for line_num, line in enumerate(lines):
                    # If line contains a date, it might be a transaction
                    date_match = re.search(date_pattern, line)
                    if date_match:
                        # Try to find amounts
                        amounts = re.findall(amount_pattern, line)
                        
                        # If we found a date and at least one amount, it's likely a transaction
                        if amounts:
                            # Parse date
                            date_str = date_match.group(1)
                            try:
                                date = pd.to_datetime(date_str)
                            except:
                                # Try different formats
                                for fmt in ['%d/%m/%Y', '%m/%d/%Y', '%d-%m-%Y', '%m-%d-%Y', 
                                            '%d/%m/%y', '%m/%d/%y', '%d-%m-%y', '%m-%d-%y']:
                                    try:
                                        date = pd.to_datetime(date_str, format=fmt)
                                        break
                                    except:
                                        date = None
                            
                            # Skip if we couldn't parse the date
                            if date is None:
                                continue
                            
                            # Extract description (everything between date and first amount)
                            date_end = date_match.span()[1]
                            first_amount_pos = line.find(amounts[0])
                            
                            if date_end < first_amount_pos:
                                description = line[date_end:first_amount_pos].strip()
                            else:
                                description = ""
                            
                            # Default values
                            debit = 0.0
                            credit = 0.0
                            balance = None
                            
                            # Parse amounts based on position and count
                            if len(amounts) >= 3:  # Likely has debit, credit, and balance
                                # Parse each amount
                                parsed_amounts = [parse_amount(amt) for amt in amounts]
                                
                                # Typically, the rightmost amount is balance
                                balance = parsed_amounts[-1]
                                
                                # Check the signs of the remaining amounts to determine debit/credit
                                if parsed_amounts[0] < 0:
                                    debit = abs(parsed_amounts[0])
                                else:
                                    credit = parsed_amounts[0]
                                    
                                if len(parsed_amounts) > 2:
                                    if parsed_amounts[1] < 0:
                                        debit = abs(parsed_amounts[1])
                                    else:
                                        credit = parsed_amounts[1]
                                
                            elif len(amounts) == 2:  # Likely has amount and balance
                                # Parse amounts
                                first_amount = parse_amount(amounts[0])
                                second_amount = parse_amount(amounts[1])
                                
                                # Typically, the rightmost amount is balance
                                balance = second_amount
                                
                                # First amount is likely debit or credit
                                if first_amount < 0:
                                    debit = abs(first_amount)
                                else:
                                    credit = first_amount
                                
                            elif len(amounts) == 1:  # Just an amount
                                amount = parse_amount(amounts[0])
                                if amount < 0:
                                    debit = abs(amount)
                                else:
                                    credit = amount
                            
                            # Add transaction
                            transactions.append({
                                'Date': date,
                                'Transaction Details': description,
                                'Debit': debit,
                                'Credit': credit,
                                'Balance': balance if balance is not None else 0.0
                            })
    
    except Exception as e:
        st.error(f"Error in simple extraction: {str(e)}")
    
    # Convert to DataFrame
    if transactions:
        df = pd.DataFrame(transactions)
        # Add Time column
        df['Time'] = df['Date'].astype(np.int64) // 10**9
        # Calculate Amount as Credit - Debit
        df['Amount'] = df['Credit'] - df['Debit']
        # Sort by date
        df = df.sort_values('Date').reset_index(drop=True)
        return df
    else:
        # Return empty DataFrame with required columns
        return pd.DataFrame(columns=['Date', 'Time', 'Transaction Details', 'Debit', 'Credit', 'Amount', 'Balance'])

def parse_amount(amount_str):
    """
    Parse amount string to float.
    
    Args:
        amount_str (str): Amount string
        
    Returns:
        float: Parsed amount
    """
    if not amount_str:
        return 0.0
    
    # Remove currency symbols and commas
    cleaned = re.sub(r'[$,]', '', amount_str)
    
    # Check for explicit indicators
    is_negative = '-' in cleaned or 'dr' in cleaned.lower()
    
    # Remove non-numeric characters except decimal point
    cleaned = re.sub(r'[^0-9.\-]', '', cleaned)
    
    try:
        amount = float(cleaned)
        # Apply negative if indicators found but amount is positive
        if is_negative and amount > 0:
            amount = -amount
        return amount
    except:
        return 0.0

def convert_statement_to_transactions(pdf_file):
    """
    Convert a bank statement PDF to a DataFrame of transactions.
    
    Args:
        pdf_file (UploadedFile): Streamlit uploaded file
        
    Returns:
        pandas.DataFrame: DataFrame with transactions
    """
    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(pdf_file.getvalue())
        temp_path = temp_file.name
    
    try:
        # Process the PDF with direct approach
        st.info("Extracting bank statement data...")
        transactions_df = extract_transactions_simple(temp_path)
        
        if not transactions_df.empty:
            st.success(f"Successfully extracted {len(transactions_df)} transactions from the statement.")
            return transactions_df
        else:
            st.error("No transactions could be extracted. The PDF format may not be supported.")
            # Return minimal DataFrame as fallback
            return pd.DataFrame({
                'Date': [pd.to_datetime('today')],
                'Time': [pd.to_datetime('today').timestamp()],
                'Transaction Details': ["No transactions found"],
                'Debit': [0.0],
                'Credit': [0.0],
                'Amount': [0.0],
                'Balance': [0.0]
            })
    
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        # Return minimal DataFrame as fallback
        return pd.DataFrame({
            'Date': [pd.to_datetime('today')],
            'Time': [pd.to_datetime('today').timestamp()],
            'Transaction Details': ["Error processing PDF"],
            'Debit': [0.0],
            'Credit': [0.0],
            'Amount': [0.0],
            'Balance': [0.0]
        })
    
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.unlink(temp_path)

def display_transactions(df):
    """
    Display transactions with edit options.
    
    Args:
        df (pandas.DataFrame): Transaction DataFrame
        
    Returns:
        pandas.DataFrame: Potentially modified DataFrame
    """
    st.subheader("Bank Statement Transactions")
    
    # Ensure all the expected columns exist
    expected_columns = ['Date', 'Transaction Details', 'Debit', 'Credit', 'Amount', 'Balance']
    for col in expected_columns:
        if col not in df.columns:
            if col == 'Date':
                df[col] = pd.to_datetime('today')
            elif col in ['Debit', 'Credit', 'Amount', 'Balance']:
                df[col] = 0.0
            else:
                df[col] = ""
    
    # Create a display version with formatted Date
    display_df = df.copy()
    if 'Date' in display_df.columns:
        display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
    
    # Show data in bank statement format
    display_columns = ['Date', 'Transaction Details', 'Debit', 'Credit', 'Balance']
    st.dataframe(display_df[display_columns])
    
    # Tabs for editing and export
    tabs = st.tabs(["Add Transaction", "Edit/Delete", "Export"])
    
    with tabs[0]:
        st.subheader("Add New Transaction")
        
        with st.form("add_transaction"):
            col1, col2 = st.columns(2)
            
            with col1:
                new_date = st.date_input("Date", value=pd.to_datetime('today'))
                transaction_type = st.radio("Type", ["Debit (Payment)", "Credit (Deposit)"])
            
            with col2:
                amount = st.number_input("Amount", min_value=0.0, step=0.01, format="%.2f")
                balance = st.number_input("Balance", step=0.01, format="%.2f")
            
            details = st.text_input("Transaction Details")
            
            submit = st.form_submit_button("Add Transaction")
            
            if submit:
                # Create new row
                new_row = {
                    'Date': pd.to_datetime(new_date),
                    'Time': pd.to_datetime(new_date).timestamp(),
                    'Transaction Details': details,
                    'Balance': balance
                }
                
                if transaction_type.startswith("Debit"):
                    new_row['Debit'] = amount
                    new_row['Credit'] = 0.0
                    new_row['Amount'] = -amount
                else:
                    new_row['Debit'] = 0.0
                    new_row['Credit'] = amount
                    new_row['Amount'] = amount
                
                # Add to DataFrame
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                df = df.sort_values('Date').reset_index(drop=True)
                
                st.success("Transaction added!")
                
                # Update display
                display_df = df.copy()
                display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
                st.dataframe(display_df[display_columns])
    
    with tabs[1]:
        st.subheader("Edit or Delete Transactions")
        
        if st.checkbox("Enable filtering"):
            # Date filter
            if 'Date' in df.columns:
                min_date = df['Date'].min().date()
                max_date = df['Date'].max().date()
                date_range = st.date_input("Date range", value=(min_date, max_date))
                
                if len(date_range) == 2:
                    df_filtered = df[
                        (df['Date'].dt.date >= date_range[0]) &
                        (df['Date'].dt.date <= date_range[1])
                    ]
                else:
                    df_filtered = df
            else:
                df_filtered = df
            
            # Transaction type filter
            transaction_types = []
            col1, col2 = st.columns(2)
            with col1:
                if st.checkbox("Include deposits", value=True):
                    transaction_types.append("Credit")
            with col2:
                if st.checkbox("Include payments", value=True):
                    transaction_types.append("Debit")
            
            if transaction_types:
                if "Credit" in transaction_types and "Debit" not in transaction_types:
                    df_filtered = df_filtered[df_filtered['Credit'] > 0]
                elif "Debit" in transaction_types and "Credit" not in transaction_types:
                    df_filtered = df_filtered[df_filtered['Debit'] > 0]
            
            # Display filtered data
            st.write(f"Showing {len(df_filtered)} of {len(df)} transactions")
            
            # Display with formatted date
            display_filtered = df_filtered.copy()
            display_filtered['Date'] = display_filtered['Date'].dt.strftime('%Y-%m-%d')
            st.dataframe(display_filtered[display_columns])
            
            # Delete option
            if st.button("Delete filtered transactions"):
                df = df.drop(df_filtered.index).reset_index(drop=True)
                st.success(f"Deleted {len(df_filtered)} transactions")
                
                # Update display
                display_df = df.copy()
                display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
                st.dataframe(display_df[display_columns])
    
    with tabs[2]:
        st.subheader("Export Data")
        
        export_format = st.radio("Format", ["CSV", "Excel"])
        
        if export_format == "CSV":
            csv = df.to_csv(index=False)
            st.download_button(
                "Download CSV",
                data=csv,
                file_name="bank_transactions.csv",
                mime="text/csv"
            )
        else:
            # Create Excel file in memory
            buffer = io.BytesIO()
            
            try:
                with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
                    # Convert datetime to string for Excel
                    excel_df = df.copy()
                    excel_df['Date'] = excel_df['Date'].dt.strftime('%Y-%m-%d')
                    
                    # Write to Excel
                    excel_df.to_excel(writer, sheet_name='Transactions', index=False)
                    
                    # Get workbook and worksheet objects
                    workbook = writer.book
                    worksheet = writer.sheets['Transactions']
                    
                    # Add formats
                    money_format = workbook.add_format({'num_format': '#,##0.00'})
                    date_format = workbook.add_format({'num_format': 'yyyy-mm-dd'})
                    
                    # Apply formats to columns
                    worksheet.set_column('A:A', 12, date_format)  # Date
                    worksheet.set_column('C:F', 12, money_format)  # Money columns
                    worksheet.set_column('B:B', 40)  # Transaction details
                
                # Get Excel data
                buffer.seek(0)
                
                st.download_button(
                    "Download Excel",
                    data=buffer,
                    file_name="bank_transactions.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
            except Exception as e:
                st.error(f"Error creating Excel file: {str(e)}")
                st.info("Please install xlsxwriter package to enable Excel export.")
    
    return df