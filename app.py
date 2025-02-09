import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from auth import check_password, create_user, initialize_auth, get_user_id
from model.fraud_model import CreditCardFraudModel
from utils import load_and_validate_csv, show_success, show_error
from models import Transaction, get_db
from sqlalchemy import desc

def save_transactions(df, user_id, fraud_probs):
    """Save transactions to database"""
    db = next(get_db())
    for idx, row in df.iterrows():
        transaction = Transaction(
            user_id=user_id,
            time=row['Time'],
            amount=row['Amount'],
            is_fraud=(fraud_probs[idx] > 0.5)  # Convert probability to binary prediction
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
    if 'model' not in st.session_state:
        st.session_state.model = CreditCardFraudModel()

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
        tabs = st.tabs(["Upload Transactions", "Transaction History", "Model Insights"])

        with tabs[0]:
            st.header("Upload Transaction Data")
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

            if uploaded_file is not None:
                try:
                    with st.spinner("Processing data..."):
                        df = load_and_validate_csv(uploaded_file)

                        if df is not None:
                            # Calculate transaction frequency
                            df['Frequency'] = 1  # Placeholder for actual frequency calculation

                            # Prepare features for prediction
                            features = np.column_stack([
                                df['Amount'].values,
                                df['Time'].values,
                                df['Frequency'].values
                            ])

                            # Get fraud probabilities
                            fraud_probs = st.session_state.model.predict(features)
                            df['Fraud Probability'] = fraud_probs
                            df['is_fraud'] = fraud_probs > 0.5

                            # Save to database
                            user_id = get_user_id(st.session_state.username)
                            save_transactions(df, user_id, fraud_probs)

                            # Display statistics
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Transactions", len(df))
                            with col2:
                                fraud_count = len(df[df['is_fraud']])
                                st.metric("Fraudulent Transactions", fraud_count)
                            with col3:
                                fraud_percentage = (fraud_count / len(df)) * 100
                                st.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

                            # Visualizations
                            st.subheader("Transaction Analysis")

                            # Amount Distribution
                            fig1 = px.histogram(df, x="Amount", color="is_fraud",
                                             color_discrete_map={0: "blue", 1: "red"},
                                             labels={"is_fraud": "Fraud Status"},
                                             title="Distribution of Transaction Amounts")
                            st.plotly_chart(fig1)

                            # Fraud Probability Distribution
                            fig2 = px.histogram(df, x="Fraud Probability",
                                             title="Distribution of Fraud Probabilities")
                            st.plotly_chart(fig2)

                            # Display fraudulent transactions
                            if fraud_count > 0:
                                st.subheader("Fraudulent Transactions")
                                fraud_df = df[df['is_fraud']].sort_values(
                                    by='Fraud Probability', ascending=False
                                )
                                st.dataframe(fraud_df[['Time', 'Amount', 'Fraud Probability']])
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

        with tabs[2]:
            st.header("Model Insights")

            # Display feature importance
            importance = st.session_state.model.get_feature_importance()
            st.subheader("Feature Importance")
            fig = px.bar(
                x=list(importance.keys()),
                y=list(importance.values()),
                title="Feature Importance in Fraud Detection"
            )
            st.plotly_chart(fig)

            # Model information
            st.subheader("Model Information")
            st.write("""
            This fraud detection model uses a Random Forest Classifier trained on synthetic transaction data.
            The model considers the following features:
            - Transaction Amount
            - Time of Transaction
            - Transaction Frequency

            The model assigns a probability score to each transaction, with higher scores indicating
            a greater likelihood of fraud. Transactions with a probability above 0.5 are flagged as fraudulent.
            """)
    else:
        st.info("Please login or register to use the fraud detection system.")

if __name__ == "__main__":
    main()