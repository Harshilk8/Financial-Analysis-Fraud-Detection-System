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
    # Page configuration with custom CSS
    st.set_page_config(
        page_title="Credit Card Fraud Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS
    st.markdown("""
        <style>
        .main {
            padding: 2rem;
        }
        .stButton>button {
            width: 100%;
            border-radius: 5px;
            height: 3em;
            background-color: #FF4B4B;
            color: white;
        }
        .stTextInput>div>div>input {
            border-radius: 5px;
        }
        h1 {
            color: #FF4B4B;
            font-weight: 700;
            margin-bottom: 2rem;
        }
        h2 {
            font-weight: 600;
            margin-top: 2rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 2rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 3rem;
        }
        </style>
    """, unsafe_allow_html=True)

    # Initialize session state
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'username' not in st.session_state:
        st.session_state.username = None
    if 'model' not in st.session_state:
        st.session_state.model = CreditCardFraudModel()

    initialize_auth()

    # Main title with icon
    st.title("🛡️ Credit Card Fraud Detection System")

    # Authentication sidebar with improved styling
    with st.sidebar:
        st.markdown("## 🔐 Authentication")
        if not st.session_state.authenticated:
            tab1, tab2 = st.tabs(["🔑 Login", "📝 Register"])

            with tab1:
                login_username = st.text_input("Username", key="login_username")
                login_password = st.text_input("Password", type="password", key="login_password")
                if st.button("Login", key="login_button"):
                    if check_password(login_username, login_password):
                        st.session_state.authenticated = True
                        st.session_state.username = login_username
                        show_success("Successfully logged in! 🎉")
                        st.rerun()
                    else:
                        show_error("Invalid credentials! 🚫")

            with tab2:
                reg_username = st.text_input("Username", key="reg_username")
                reg_password = st.text_input("Password", type="password", key="reg_password")
                reg_password_confirm = st.text_input("Confirm Password", type="password")
                if st.button("Register", key="register_button"):
                    if reg_password != reg_password_confirm:
                        show_error("Passwords don't match! ❌")
                    elif create_user(reg_username, reg_password):
                        show_success("Registration successful! Please login. ✅")
                    else:
                        show_error("Username already exists! ⚠️")
        else:
            st.markdown(f"### 👋 Welcome, {st.session_state.username}!")
            if st.button("Logout 🚪", key="logout_button"):
                st.session_state.authenticated = False
                st.session_state.username = None
                st.rerun()

    # Main content with improved styling
    if st.session_state.authenticated:
        tabs = st.tabs(["📤 Upload Transactions", "📊 Transaction History", "🔍 Model Insights"])

        with tabs[0]:
            st.markdown("### Upload Transaction Data")
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

            if uploaded_file is not None:
                try:
                    with st.spinner("Processing data... 🔄"):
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

                            # Display statistics in a modern card layout
                            st.markdown("### 📈 Transaction Overview")
                            cols = st.columns(3)
                            with cols[0]:
                                st.metric("Total Transactions 📊", len(df))
                            with cols[1]:
                                fraud_count = len(df[df['is_fraud']])
                                st.metric("Fraudulent Transactions 🚨", fraud_count)
                            with cols[2]:
                                fraud_percentage = (fraud_count / len(df)) * 100
                                st.metric("Fraud Percentage ⚠️", f"{fraud_percentage:.2f}%")

                            # Enhanced visualizations
                            st.markdown("### 📊 Transaction Analysis")

                            # Amount Distribution with modern styling
                            fig1 = px.histogram(df, x="Amount", color="is_fraud",
                                             color_discrete_map={False: "#4B8BFF", True: "#FF4B4B"},
                                             labels={"is_fraud": "Fraud Status"},
                                             title="Distribution of Transaction Amounts")
                            fig1.update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                title_font_size=20
                            )
                            st.plotly_chart(fig1, use_container_width=True)

                            # Fraud Probability Distribution
                            fig2 = px.histogram(df, x="Fraud Probability",
                                             title="Distribution of Fraud Probabilities",
                                             color_discrete_sequence=["#4B8BFF"])
                            fig2.update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                title_font_size=20
                            )
                            st.plotly_chart(fig2, use_container_width=True)

                            # Display fraudulent transactions in a modern table
                            if fraud_count > 0:
                                st.markdown("### 🚨 Fraudulent Transactions")
                                fraud_df = df[df['is_fraud']].sort_values(
                                    by='Fraud Probability', ascending=False
                                )
                                st.dataframe(
                                    fraud_df[['Time', 'Amount', 'Fraud Probability']],
                                    use_container_width=True,
                                    hide_index=True
                                )
                            else:
                                st.success("✅ No fraudulent transactions detected!")

                except Exception as e:
                    show_error(f"Error processing file: {str(e)}")

        with tabs[1]:
            st.markdown("### 📜 Transaction History")
            user_id = get_user_id(st.session_state.username)
            transactions = get_user_transactions(user_id)

            if transactions:
                df_history = pd.DataFrame([{
                    'Time': t.time,
                    'Amount': t.amount,
                    'Is Fraud': '🚨 Yes' if t.is_fraud else '✅ No',
                    'Date': t.created_at.strftime('%Y-%m-%d %H:%M:%S')
                } for t in transactions])

                st.dataframe(df_history, use_container_width=True, hide_index=True)
            else:
                st.info("📭 No transaction history found. Upload some transactions to get started!")

        with tabs[2]:
            st.markdown("### 🎯 Model Insights")

            # Feature importance with modern styling
            importance = st.session_state.model.get_feature_importance()
            st.markdown("#### Feature Importance")
            fig = px.bar(
                x=list(importance.keys()),
                y=list(importance.values()),
                title="Feature Importance in Fraud Detection",
                color_discrete_sequence=["#FF4B4B"]
            )
            fig.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                title_font_size=20
            )
            st.plotly_chart(fig, use_container_width=True)

            # Model information with better formatting
            st.markdown("#### 🤖 Model Information")
            st.markdown("""
            This fraud detection model uses a Random Forest Classifier trained on synthetic transaction data.

            The model considers the following features:
            - 💰 **Transaction Amount**: Value of the transaction
            - ⏰ **Time of Transaction**: When the transaction occurred
            - 📊 **Transaction Frequency**: How often transactions occur

            The model assigns a probability score to each transaction, with higher scores indicating
            a greater likelihood of fraud. Transactions with a probability above 0.5 are flagged as fraudulent.
            """)
    else:
        st.info("🔒 Please login or register to use the fraud detection system.")

if __name__ == "__main__":
    main()