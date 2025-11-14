import streamlit as st
import numpy as np
import pickle
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
import pandas as pd

# --- PAGE THEME ---
st.set_page_config(
    page_title="ML Classifier Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3875/3875432.png", width=100)
    st.title("🤖 ML Classifier App")
    st.markdown("""
    Predict class names using:
    - SVC (Binary & Multiclass)
    - Logistic Regression (Binary & Multi)

    * Powered by **Machine Learning** & **MongoDB**!
    """)
    st.markdown("---")
    st.write("#### 📦 Project Details")
    st.markdown("""
    - **Tech:** Streamlit Web UI  
    - **Models:** 5 scikit-learn pickles  
    - **Database:** MongoDB Atlas  
    - **Deployment:** GitHub + Streamlit Cloud  
    - **Responsive:** Works on PC, tablet, phone
    """)
    st.markdown("---")
    st.write("Made with 🤖, 🚀 and ❤️ by Kamran Sohail")

# --- MONGO CONNECTION ---
uri = "mongodb+srv://Kamran:kamran1234@cluster0.age032x.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
client = MongoClient(uri, server_api=ServerApi('1'))
db = client['Machine_Learning']
collection = db["Multi_Model_Classification"]

# --- MODEL LOADERS (one function per model) ---
@st.cache_resource(show_spinner=False)
def load_svc_binary():
    try:
        with open('svm_binary.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Error loading SVC Binary Model: {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_svc_multi():
    try:
        with open('svm_multi.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Error loading SVC Multi Model: {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_logistics_binary():
    try:
        with open('logistics_binary.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Error loading Logistic Regression Binary Model: {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_logistics_multi_ovr():
    try:
        with open('logistics_multi_ovr.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Error loading Logistic Regression Multi (OVR) Model: {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_logistics_multinomial_svc():
    try:
        with open('logistics_multinomial_svc.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"❌ Error loading Logistic Regression Multi (Multinomial/SVC) Model: {e}")
        return None

# --- MODEL SELECTION MAP ---
model_loaders = {
    "SVC Binary": load_svc_binary,
    "SVC Multi": load_svc_multi,
    "Logistic Regression Binary": load_logistics_binary,
    "Logistic Regression Multi (OVR)": load_logistics_multi_ovr,
    "Logistic Regression Multi (Multinomial/SVC)": load_logistics_multinomial_svc,
}

class_labels = {
    0: "setosa",
    1: "versicolor",
    2: "virginica"
}

# ---- UI ----
st.markdown("<h1 style='text-align: center; color: #0074D9;'>🤖 Multi-Model Classifier App</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='color: #FF4136; text-align: center;'>Select a model, enter your features, get instant class prediction! 🎯</h4>", unsafe_allow_html=True)
st.markdown("---")

feature_names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
tooltips = [
    "Sepal length in centimeters",
    "Sepal width in centimeters",
    "Petal length in centimeters",
    "Petal width in centimeters"
]

with st.form(key="prediction-form"):
    st.subheader("📄 Enter your input features:")
    input_values = []
    cols = st.columns([1, 1])
    for idx, name in enumerate(feature_names):
        col = cols[idx % 2]
        val = col.number_input(
            f"{name.upper()}",
            value=0.0,
            step=0.01,
            help=tooltips[idx],
            format="%.2f"
        )
        input_values.append(val)
    st.markdown("---")
    model_type = st.radio(
        "🤖 Choose Classification Model:",
        list(model_loaders.keys()),
        help="Pick which trained model to use for prediction."
    )
    submit_btn = st.form_submit_button("🚀 Predict Class")

if submit_btn:
    input_array = np.array([input_values])
    model_loader_func = model_loaders[model_type]
    model = model_loader_func()
    if model is None:
        st.error("❌ Model could not be loaded. Check your .pkl files!")
    else:
        try:
            pred = model.predict(input_array)
            pred_class_idx = int(pred[0])
            pred_class_name = class_labels.get(pred_class_idx, f"Class {pred_class_idx}")
            st.balloons()
            st.markdown(
                f"<div style='background-color:#8EE4AF;padding:18px;border-radius:10px;text-align:center;'>"
                f"🎯 <b>Predicted Class:</b> <span style='color:#FF4136;font-size:24px'>{pred_class_name}</span>"
                f"</div>", unsafe_allow_html=True
            )

            # MongoDB log
            record = {feature_names[i]: input_values[i] for i in range(len(feature_names))}
            record["ModelUsed"] = model_type
            record["PredictionIndex"] = pred_class_idx
            record["PredictionName"] = pred_class_name
            collection.insert_one(record)
            st.success("🗄️ Prediction & input saved to database!")

            st.markdown("---")
            st.subheader("📈 Recent Predictions (last 5):")
            try:
                data = pd.DataFrame(list(collection.find().sort("_id", -1).limit(5)))
                if len(data) > 0:
                    data = data.drop(columns='_id')
                    st.dataframe(data, use_container_width=True)
                else:
                    st.info("No previous predictions found.")
            except Exception as error:
                st.error(f"Could not fetch previous predictions: {error}")
        except Exception as e:
            st.error(f"❌ Error during prediction or saving to database: {e}")

st.markdown(
    """
    <div style='text-align:center;color:#0074D9;font-size:18px;'>
    <b>Multi-model classification app with Streamlit, MongoDB & end-to-end UI.<br>
    Made with 🤖, 🚀 and ❤️ by Kamran Sohail</b>
    </div>
    """, unsafe_allow_html=True
)
