import streamlit as st
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

# Page Configuration
st.set_page_config(
    page_title="Bank Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

# Load ML Model
@st.cache_resource
def load_model():
    return joblib.load("fraud_model.pkl")

model = load_model()

# Store Transaction History
if "transactions" not in st.session_state:
    st.session_state.transactions = []

# Sidebar
st.sidebar.title("🏦 BANK SYSTEM")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Fraud Detection",
        "Transaction History",
        "About"
    ]
)

# Convert history into DataFrame
df = pd.DataFrame(st.session_state.transactions)

# DASHBOARD
if page == "Dashboard":

    st.title("🏦 Bank Fraud Detection System")
    st.subheader("AI Based Transaction Monitoring")

    st.divider()

    total = len(st.session_state.transactions)

    fraud_count = 0
    genuine_count = 0

    if not df.empty:
        fraud_count = len(df[df["Result"] == "Fraud"])
        genuine_count = len(df[df["Result"] == "Genuine"])

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total)
    col2.metric("Fraud Transactions", fraud_count)
    col3.metric("Genuine Transactions", genuine_count)

    st.divider()

    st.subheader("📊 Transaction Statistics")

    if total > 0:

        chart_data = pd.DataFrame({
            "Category": ["Fraud", "Genuine"],
            "Count": [fraud_count, genuine_count]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

    else:
        st.info("No transactions available. Analyze a transaction first.")

    st.divider()

    st.subheader("Recent Transactions")

    if not df.empty:
        st.dataframe(
            df.tail(5),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Transaction history is empty.")

    st.divider()

    st.subheader("System Features")

    st.write("🔍 Transaction Analysis")
    st.write("🤖 Machine Learning Prediction")
    st.write("🚨 Fraud Detection Alert")
    st.write("📊 Transaction Monitoring")
    st.write("📁 Transaction History")
    st.write("📥 Download CSV Report")

# FRAUD DETECTION
elif page == "Fraud Detection":

    st.title("🔍 Fraud Detection")

    st.write("Enter your transaction details.")

    with st.form("fraud_form"):

        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=0.0,
            value=1000.0
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            ["UPI", "ATM", "Online", "Bank Transfer"]
        )

        location = st.text_input(
            "Transaction Location",
            placeholder="Enter city name"
        )

        account_age = st.number_input(
            "Account Age (Years)",
            min_value=0,
            value=2
        )

        submit = st.form_submit_button(
            "Analyze Transaction"
        )

    if submit:

        if not location.strip():
            st.warning("Please enter transaction location.")

        else:

            type_mapping = {
                "UPI": 0,
                "ATM": 1,
                "Online": 2,
                "Bank Transfer": 3
            }

            transaction_code = type_mapping[transaction_type]

            input_data = np.array([[
                amount,
                transaction_code,
                account_age
            ]])

            prediction = model.predict(input_data)[0]

            if prediction == 1:
                result = "Fraud"
            else:
                result = "Genuine"

            # Save Transaction
            transaction = {
                "Date & Time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Amount": amount,
                "Type": transaction_type,
                "Location": location,
                "Account Age": account_age,
                "Result": result
            }

            st.session_state.transactions.append(transaction)

            # Display Result
            st.divider()

            st.subheader("Transaction Analysis Result")

            st.write("Amount: ₹", amount)
            st.write("Type:", transaction_type)
            st.write("Location:", location)
            st.write("Account Age:", account_age, "years")

            if prediction == 1:

                st.error("🚨 FRAUD TRANSACTION DETECTED!")

                st.warning(
                    "This transaction is classified as suspicious "
                    "by the demonstration ML model."
                )

            else:

                st.success("✅ GENUINE TRANSACTION")

                st.info(
                    "This transaction is classified as genuine "
                    "by the demonstration ML model."
                )

            st.success("Transaction saved to history!")

# TRANSACTION HISTORY
elif page == "Transaction History":

    st.title("📁 Transaction History")

    st.write("View all analyzed transactions.")

    if not df.empty:

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Download CSV
        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Transaction Report",
            data=csv,
            file_name="bank_transaction_history.csv",
            mime="text/csv"
        )

        st.divider()

        if st.button("🗑️ Clear Transaction History"):

            st.session_state.transactions = []

            st.rerun()

    else:

        st.info("No transaction history available.")

# ABOUT
elif page == "About":

    st.title("About Project")

    st.write("""
    Bank Fraud Detection System is a Python-based
    Machine Learning application.

    It helps identify suspicious banking transactions
    using a trained Machine Learning model.

    Technologies Used:

    - Python
    - Streamlit
    - NumPy
    - Pandas
    - Scikit-learn
    - Random Forest Algorithm

    Features:

    - Transaction Analysis
    - Fraud Detection
    - Genuine Transaction Identification
    - Transaction History
    - Data Visualization
    - CSV Report Download
    """)

    st.success(
        "Machine Learning Model Connected Successfully!"
    )

    st.caption(
        "Academic demonstration project. "
        "Predictions should not be used for real banking decisions."
    )