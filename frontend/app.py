from scipy import io
import streamlit as st
import requests
from PIL import Image
import torch
import torchvision.transforms as transforms

# Backend URL
API_URL = "http://127.0.0.1:8000"

st.title("Adversarial Robustness Testing Platform (Prototype)")

# --- Upload model ---
uploaded_file = st.file_uploader("Upload PyTorch model (.pt)", type=["pt"])
if uploaded_file:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/octet-stream")}
    response = requests.post(f"{API_URL}/upload_model/", files=files)

    if response.status_code == 200:
        st.success(f"Uploaded: {uploaded_file.name}")
        st.session_state["model_filename"] = uploaded_file.name
    else:
        st.error("Upload failed!")

# --- Dataset selection ---
dataset_choice = st.selectbox(
    "Choose dataset",
    options=["MNIST"],  # only MNIST for now
    index=0
)
st.session_state["dataset"] = dataset_choice

# --- Attack settings ---
epsilon = st.slider("FGSM Epsilon", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

# --- Run attack ---
if st.button("Run FGSM Attack") and uploaded_file:
    with st.spinner("Running attack..."):
        result = requests.post(
            f"{API_URL}/run_attack/",
            params={
                "filename": st.session_state["model_filename"],
                "epsilon": epsilon,
                "dataset": st.session_state["dataset"]
            }
        )
        print("Status:", result.status_code)
        print("Response text:", result.text)
        data = result.json()
        if "error" in data:
            st.error(data["error"])
        else:
            st.success("Attack completed!")
            st.metric("Clean Accuracy", f"{data['clean_accuracy']}%")
            st.metric("Adversarial Accuracy", f"{data['adversarial_accuracy']}%")
            
            # Display adversarial image
            img_response = requests.get(f"{API_URL}/get_adv_image/")
            adv_img = Image.open(io.BytesIO(img_response.content))
            st.image(adv_img, caption="Original vs. Adversarial Sample", use_column_width=True)
            with open(data["report_file"], "rb") as f:
                st.download_button("Download PDF Report", f, file_name="adversarial_report.pdf")
