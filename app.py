import streamlit as st
import pandas as pd
import plotly.express as px
from auth import check_password, create_user, initialize_auth, get_user_id
from fraud_detector import FraudDetector
from utils import load_and_validate_csv, show_success, show_error
from models import Transaction, get_db
from sqlalchemy import desc

def save_transactions(df, user_id):
    """Save transactions to database"""
    db = next(get_db())
    for _, row in df.iterrows():
        transaction = Transaction(
            user_id=user_id,
            time=row['Time'],
            amount=row['Amount'],
            is_fraud=row['is_fraud']
        )
        db.add(transaction)
    db.commit()

def get_user_transactions(user_id):
    """Get user's transaction history"""
    db = next(get_db())
    return db.query(Transaction).filter(
        Transaction.user_id == user_id
    ).order_by(desc(Transaction.created_at)).all()

def main():
    st.set_page_config(
        page_title="Credit Card Fraud Detection",
        page_icon="🔒",
        layout="wide"
    )

    # Initialize session state
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'username' not in st.session_state:
        st.session_state.username = None

    initialize_auth()

    st.title("Credit Card Fraud Detection System")

    # Authentication sidebar
    with st.sidebar:
        st.header("Authentication")
        if not st.session_state.authenticated:
            tab1, tab2 = st.tabs(["Login", "Register"])

            with tab1:
                login_username = st.text_input("Username", key="login_username")
                login_password = st.text_input("Password", type="password", key="login_password")
                if st.button("Login"):
                    if check_password(login_username, login_password):
                        st.session_state.authenticated = True
                        st.session_state.username = login_username
                        show_success("Successfully logged in!")
                        st.rerun()
                    else:
                        show_error("Invalid credentials!")

            with tab2:
                reg_username = st.text_input("Username", key="reg_username")
                reg_password = st.text_input("Password", type="password", key="reg_password")
                reg_password_confirm = st.text_input("Confirm Password", type="password")
                if st.button("Register"):
                    if reg_password != reg_password_confirm:
                        show_error("Passwords don't match!")
                    elif create_user(reg_username, reg_password):
                        show_success("Registration successful! Please login.")
                    else:
                        show_error("Username already exists!")
        else:
            st.write(f"Welcome, {st.session_state.username}!")
            if st.button("Logout"):
                st.session_state.authenticated = False
                st.session_state.username = None
                st.rerun()

    # Main content
    if st.session_state.authenticated:
        tabs = st.tabs(["Upload Transactions", "Transaction History"])

        with tabs[0]:
            st.header("Upload Transaction Data")
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

            if uploaded_file is not None:
                try:
                    with st.spinner("Processing data..."):
                        df = load_and_validate_csv(uploaded_file)

                        if df is not None:
                            # Initialize and use fraud detector
                            detector = FraudDetector()
                            predictions = detector.predict(df)

                            # Add predictions to dataframe
                            df['is_fraud'] = predictions

                            # Save to database
                            user_id = get_user_id(st.session_state.username)
                            save_transactions(df, user_id)

                            # Display statistics
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Transactions", len(df))
                            with col2:
                                fraud_count = len(df[df['is_fraud'] == 1])
                                st.metric("Fraudulent Transactions", fraud_count)
                            with col3:
                                fraud_percentage = (fraud_count / len(df)) * 100
                                st.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

                            # Visualizations
                            st.subheader("Transaction Amount Distribution")
                            fig = px.histogram(df, x="Amount", color="is_fraud",
                                            color_discrete_map={0: "blue", 1: "red"},
                                            labels={"is_fraud": "Fraud Status"},
                                            title="Distribution of Transaction Amounts")
                            st.plotly_chart(fig)

                            # Display fraudulent transactions
                            if fraud_count > 0:
                                st.subheader("Fraudulent Transactions")
                                st.dataframe(df[df['is_fraud'] == 1])
                            else:
                                st.success("No fraudulent transactions detected!")

                except Exception as e:
                    show_error(f"Error processing file: {str(e)}")

        with tabs[1]:
            st.header("Transaction History")
            user_id = get_user_id(st.session_state.username)
            transactions = get_user_transactions(user_id)

            if transactions:
                df_history = pd.DataFrame([{
                    'Time': t.time,
                    'Amount': t.amount,
                    'Is Fraud': t.is_fraud,
                    'Date': t.created_at
                } for t in transactions])

                st.dataframe(df_history)
            else:
                st.info("No transaction history found. Upload some transactions to get started!")
    else:
        st.info("Please login or register to use the fraud detection system.")

if __name__ == "__main__":
    main()