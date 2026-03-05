import joblib
import numpy as np
import streamlit as st

# --- Loading the Model's ---

#1.Classification ...
scaler = joblib.load("Scaler.pkl")
model = joblib.load("best_estimator")

#2. Regression...
scaler_reg = joblib.load("scaler_reg")
model_reg = joblib.load("Linear_Regression")

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Check Invoice📄 & Cost💰")
page = st.sidebar.radio("Select Tool:", 
                        ["Invoice Fraud Detection", 
                         "Freight Cost Prediction"])

# horitzotal line in Sidebar
st.sidebar.markdown("---")

# Bullet point in sideBar
st.sidebar.markdown("""
### 📌 App Features:
* 🕵️ Invoice Fraud Detection
* 🚚 Cost Estimator of Freight""")
# ___________________________________________________________

# ___________________________________________________________

# PAGE 1: FRAUD DETECTION

if page == "Invoice Fraud Detection":
    st.title("Invoice Fraud Detection's 🧾")
    st.subheader("Fill the detail of invoice 🖋️")

# User Input
    col1, col2 = st.columns(2)

    with col1:
        Quantity = st.number_input("Quantity", min_value = 0.0)
        total_item_dollars  = st.number_input("total_item_dollars", min_value= 0.0)
        Freight  = st.number_input("Freight", min_value = 0.0)
    

    with col2:
        days_po_to_invoice = st.number_input("days_po_to_invoice", min_value = 0)
        total_item_quality = st.number_input("Item_quality", min_value = 0.0)
        avg_receving_delay = st.number_input("Delay (Day's)", min_value = 0)
    
# preiction_of logic
    if st.button("Analyze Invoice Risk ❌ ✅"):
        input_data = np.array([[ Quantity, total_item_dollars,	
                                Freight, days_po_to_invoice	,	
                                total_item_quality,	avg_receving_delay]])
        
# Scaling New Data
        scaled_Data = scaler.transform(input_data)

# prediction from Model
        prediction = model.predict(scaled_Data)

# Checking Result
        if prediction[0] == 1:
            st.error("Risk_Detected ❌: Check this invoice manually")
        else:
            st.success("Safe: ✅")


# ___________________________________________________________

# ___________________________________________________________        

# PAGE 2: Freight Cost Prediction

elif page == "Freight Cost Prediction":
    st.title("Freight Cost Estimator 🚚")
    st.subheader("Help to predict nearby cost by Quantity and Dollar")
    
# Regresion Model
    col1, col2 = st.columns(2)
    with col1:
        Quantity = st.number_input("Quantity Of Items", min_value = 0.0)
    
    with col2:
        Dollars = st.number_input("Total Dollar's ($)", min_value = 0.0)
        
    if st.button("Predict Freight Cost"):
        reg_input = np.array([[Quantity, Dollars]])

# Scaling And Prediction 
        reg_scaler = scaler_reg.transform(reg_input) 
        prediction_rate = model_reg.predict(reg_scaler)
        
# Display result
        st.success(f"Estimated Freght Cost: {prediction_rate[0]:,.2f}")