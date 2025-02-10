import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import json
from auth import check_password, create_user, initialize_auth, get_user_id
from model.fraud_model import CreditCardFraudModel
from utils import load_and_validate_csv, show_success, show_error, load_training_data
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
            is_fraud=(fraud_probs[idx] > 0.5)
        )
        db.add(transaction)
    db.commit()

def get_user_transactions(user_id):
    """Get user's transaction history"""
    db = next(get_db())
    return db.query(Transaction).filter(
        Transaction.user_id == user_id
    ).order_by(desc(Transaction.created_at)).all()

def generate_analysis_report(df, fraud_probs, username):
    """Generates a report for transaction analysis."""
    report_data = {
        "username": username,
        "total_transactions": len(df),
        "fraudulent_transactions": len(df[df['is_fraud']]),
        "fraud_percentage": (len(df[df['is_fraud']]) / len(df)) * 100,
        "transaction_data": df.to_dict(orient='records'),
        "fraud_probabilities": fraud_probs.tolist()
    }
    filename = f"transaction_analysis_{username}.json"
    return report_data, filename

def generate_model_performance_report(metrics, feature_importance):
    """Generates a report for model performance."""
    report_data = {
        "accuracy": metrics['accuracy'],
        "precision": metrics['precision'],
        "recall": metrics['recall'],
        "f1_score": metrics['f1'],
        "confusion_matrix": metrics['confusion_matrix'].tolist(),
        "feature_importance": feature_importance
    }
    filename = "model_performance_report.json"
    return report_data, filename

def main():
    # Page configuration with custom CSS
    st.set_page_config(
        page_title="Credit Card Fraud Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

# Configure Streamlit to run on localhost
if not os.getenv('REPL_ID'):  # Check if not running on Replit
    st.config.set_option('server.address', 'localhost')
    st.config.set_option('server.port', 8501)

    # Custom CSS with improved styling
    st.markdown("""
        <style>
        .main {
            padding: 0rem;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 0rem;
            padding-left: 0rem;
            padding-right: 0rem;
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
        .dropdown {
            position: relative;
            display: inline-block;
        }
        .dropbtn {
            background-color: transparent;
            border: none;
            cursor: pointer;
            font-size: 1.2rem;
        }
        .dropdown-content {
            display: none;
            position: absolute;
            right: 0;
            background-color: #f9f9f9;
            min-width: 160px;
            box-shadow: 0px 8px 16px 0px rgba(0,0,0,0.2);
            z-index: 1;
            border-radius: 5px;
        }
        .dropdown-content button {
            color: black;
            padding: 12px 16px;
            text-decoration: none;
            display: block;
            width: 100%;
            text-align: left;
            border: none;
            background: none;
            cursor: pointer;
        }
        .dropdown:hover .dropdown-content {
            display: block;
        }
        .dropdown-content button:hover {
            background-color: #f1f1f1;
        }
        .title-container {
            background-color: #FF4B4B;
            padding: 2rem 0;
            margin-bottom: 2rem;
            text-align: center;
        }
        .title-text {
            color: white;
            font-size: 3rem;
            font-weight: 700;
            margin: 0;
            padding: 0;
        }
        .auth-container {
            max-width: 800px;
            margin: 0 auto;
            padding: 2rem;
            background-color: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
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

    # Title with new styling
    st.markdown("""
        <div class="title-container">
            <h1 class="title-text">🛡️ Credit Card Fraud Detection System</h1>
        </div>
    """, unsafe_allow_html=True)

    # Authentication container
    if not st.session_state.authenticated:
        st.markdown('<div class="auth-container">', unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["🔑 Login", "📝 Register"])

        with tab1:
            login_email = st.text_input("Email", key="login_email")
            login_password = st.text_input("Password", type="password", key="login_password")
            if st.button("Login", key="login_button"):
                if check_password(login_email, login_password):
                    st.session_state.authenticated = True
                    st.session_state.username = login_email
                    show_success("Successfully logged in! 🎉")
                    st.rerun()
                else:
                    show_error("Invalid credentials! 🚫")

        with tab2:
            reg_email = st.text_input("Email", key="reg_email")
            reg_password = st.text_input("Password", type="password", key="reg_password",
                help="Password must be at least 8 characters long")
            reg_password_confirm = st.text_input("Confirm Password", type="password")
            if st.button("Register", key="register_button"):
                if reg_password != reg_password_confirm:
                    show_error("Passwords don't match! ❌")
                elif create_user(reg_email, reg_password):
                    show_success("Registration successful! Please login. ✅")
                else:
                    show_error("Please check the error message above and try again. ⚠️")
        st.markdown('</div>', unsafe_allow_html=True)

    else:
        # Navigation bar
        nav_col1, nav_col2, nav_col3 = st.columns([1, 3, 1])
        with nav_col3:
            st.markdown(
                f"""
                <div style="display: flex; justify-content: flex-end; align-items: center; padding: 1rem;">
                    <span style="margin-right: 1rem;">{st.session_state.username}</span>
                    <div class="dropdown">
                        <button class="dropbtn">⚙️</button>
                        <div class="dropdown-content">
                            <button onclick="document.dispatchEvent(new CustomEvent('user-settings'))">Settings</button>
                            <button onclick="document.dispatchEvent(new CustomEvent('logout'))">Logout</button>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Handle logout via javascript event
            if st.button("Logout", key="logout_button", type="secondary"):
                st.session_state.authenticated = False
                st.session_state.username = None
                st.rerun()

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

                            # Add export functionality
                            st.markdown("### 📥 Export Analysis")
                            if st.button("Download Analysis Report", key="export_analysis"):
                                try:
                                    # Generate report
                                    report_data, filename = generate_analysis_report(
                                        df, fraud_probs, st.session_state.username
                                    )

                                    # Convert to JSON string
                                    json_str = json.dumps(report_data, indent=2)

                                    # Create download button
                                    st.download_button(
                                        label="📥 Download JSON Report",
                                        data=json_str,
                                        file_name=filename,
                                        mime="application/json",
                                        key="download_analysis"
                                    )

                                    show_success("Report generated successfully! Click the button above to download.")
                                except Exception as e:
                                    show_error(f"Error generating report: {str(e)}")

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

            # Add model training section
            st.markdown("#### 🔄 Train Model")
            st.markdown("""
            Upload credit card transaction datasets to train the model with real data.
            The CSV files should contain:
            - 'Time': Transaction time
            - 'Amount': Transaction amount
            - 'Class': Binary label (0 for normal, 1 for fraud)
            """)

            training_files = st.file_uploader(
                "Upload training data (CSV)",
                type="csv",
                accept_multiple_files=True,
                key="training_files"
            )

            if training_files:
                if st.button("Train Model", key="train_model"):
                    try:
                        with st.spinner("Loading and combining training data... 📊"):
                            combined_df = load_training_data(training_files)

                            if combined_df is not None:
                                st.info(f"Loaded {len(combined_df)} transactions for training")

                                # Train model and get metrics
                                metrics = st.session_state.model.train_on_real_data(combined_df)

                                # Display metrics in a modern layout
                                st.markdown("#### 📈 Training Results")
                                metric_cols = st.columns(4)

                                with metric_cols[0]:
                                    st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                                with metric_cols[1]:
                                    st.metric("Precision", f"{metrics['precision']:.2%}")
                                with metric_cols[2]:
                                    st.metric("Recall", f"{metrics['recall']:.2%}")
                                with metric_cols[3]:
                                    st.metric("F1 Score", f"{metrics['f1']:.2%}")

                                # Display confusion matrix
                                st.markdown("#### Confusion Matrix")
                                conf_matrix = metrics['confusion_matrix']
                                fig = px.imshow(
                                    conf_matrix,
                                    labels=dict(x="Predicted", y="Actual"),
                                    x=['Normal', 'Fraud'],
                                    y=['Normal', 'Fraud'],
                                    color_continuous_scale="RdBu",
                                    title="Confusion Matrix"
                                )
                                fig.update_layout(
                                    plot_bgcolor='white',
                                    paper_bgcolor='white'
                                )
                                st.plotly_chart(fig, use_container_width=True)

                                # Add export functionality for model performance
                                st.markdown("### 📥 Export Model Performance Report")
                                if st.button("Download Model Performance Report", key="export_performance"):
                                    try:
                                        # Generate report
                                        report_data, filename = generate_model_performance_report(
                                            metrics,
                                            st.session_state.model.get_feature_importance()
                                        )

                                        # Convert to JSON string
                                        json_str = json.dumps(report_data, indent=2)

                                        # Create download button
                                        st.download_button(
                                            label="📥 Download JSON Report",
                                            data=json_str,
                                            file_name=filename,
                                            mime="application/json",
                                            key="download_performance"
                                        )

                                        show_success("Report generated successfully! Click the button above to download.")
                                    except Exception as e:
                                        show_error(f"Error generating report: {str(e)}")

                                show_success("✅ Model successfully trained on real data!")
                            else:
                                show_error("❌ No valid training data found in the uploaded files")
                    except Exception as e:
                        show_error(f"Error during training: {str(e)}")

            # Feature importance with modern styling
            st.markdown("#### Feature Importance")
            importance = st.session_state.model.get_feature_importance()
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
            This fraud detection model uses a Random Forest Classifier trained on transaction data.

            The model considers the following features:
            - 💰 **Transaction Amount**: Value of the transaction
            - ⏰ **Time of Transaction**: When the transaction occurred
            - 📊 **Transaction Frequency**: How often transactions occur

            The model assigns a probability score to each transaction, with higher scores indicating
            a greater likelihood of fraud. Transactions with a probability above 0.5 are flagged as fraudulent.
            """)

    if not st.session_state.authenticated:
        st.info("🔒 Please login or register to use the fraud detection system.")

if __name__ == "__main__":
    main()