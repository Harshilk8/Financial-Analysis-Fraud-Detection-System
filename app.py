
from auth import check_password, create_user

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import json
from utils import get_user_id, save_transactions, get_user_transactions, load_training_data, generate_analysis_report, generate_model_performance_report, show_success, show_error


def main():
    st.set_page_config(
        page_title="Credit Fraud Shield", 
        page_icon="💳", 
        layout="wide",
        menu_items={
            'Get Help': None,
            'Report a bug': None,
            'About': "Credit Fraud Shield 🛡️"
        }
    )
    # Hide streamlit elements
    hide_streamlit_style = """
        <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            .stDeployButton {display: none !important;}
            div[data-testid="stToolbar"] {display: none !important;}
            .css-ch5dnh {display: none !important;}
        </style>
    """
    st.markdown(hide_streamlit_style, unsafe_allow_html=True)

    # Authentication
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if "username" not in st.session_state:
        st.session_state.username = ""

    if "model" not in st.session_state:
        from model.fraud_model import CreditCardFraudModel
        st.session_state.model = CreditCardFraudModel()

    # Login/Register page
    if not st.session_state.authenticated:
        st.title("Credit Fraud Shield 🛡️")
        col1, col2 = st.columns([2,1])
        with col1:
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            login_clicked = st.button("Login", key="login_btn", use_container_width=True)
            if login_clicked:
                if check_password(username, password):
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.success(f"Welcome, {username}!")
                    st.rerun()
                else:
                    st.error("Invalid credentials")

        st.markdown("""---""")
        st.subheader("New User? Register Here")
        new_email = st.text_input("Email", key="register_email")
        new_password = st.text_input("New Password", type="password", key="register_password")
        col1, col2 = st.columns([3,1])
        with col1:
            if st.button("Register", key="register_btn", use_container_width=True):
                if create_user(new_email, new_password):
                    st.success("✅ Registration successful!")
                    st.markdown("""
                    ### Welcome to Credit Fraud Shield! 
                    Your account has been created successfully. Please login with your credentials to get started.
                    """)
                    if st.button("Go to Login", key="goto_login"):
                        st.rerun()


    # Main app
    else:
        # Create columns for navbar
        col1, col2, col3 = st.columns([6,3,1])
        
        with col1:
            st.title("Credit Fraud Shield 🛡️")
        with col2:
            st.markdown(f"📧 {st.session_state.username}")
        with col3:
            if st.button("Logout"):
                st.session_state.authenticated = False
                st.session_state.username = ""
                st.rerun()

        tabs = st.tabs(["Real-time Analysis", "Transaction History", "Model Insights"])

        with tabs[0]:
            st.markdown("### 💸 Real-time Transaction Analysis")
            uploaded_file = st.file_uploader("Upload transaction data (CSV)", type="csv")

            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)

                    # Data preprocessing
                    df['Time'] = pd.to_datetime(df['Time'], unit='s')
                    df['Amount'] = pd.to_numeric(df['Amount'])

                    # Feature engineering (example)
                    df['Hour'] = df['Time'].dt.hour
                    df['Weekday'] = df['Time'].dt.dayofweek

                    # Select relevant features
                    features = df[['Amount', 'Hour', 'Weekday']]

                    #Handle potential errors in the model
                    try:
                        # Get fraud probabilities
                        fraud_probs = st.session_state.model.predict(features)
                    except Exception as e:
                        show_error(f"Error during prediction: {str(e)}. Please check if your model is trained properly.")
                        return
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