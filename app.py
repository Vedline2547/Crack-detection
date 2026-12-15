
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

st.set_page_config(
    page_title="Concrete Crack Detection",
    page_icon="🏗️",
    layout="wide"
)

IMG_HEIGHT = 224
IMG_WIDTH = 224

MODEL_PATH = "crack_mobilenet_final.keras"

CLASS_NAMES = ["No Crack", "Crack Detected"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))

    image_array = np.array(image, dtype=np.float32)

    image_array = np.expand_dims(image_array, axis=0)

    return image_array

def predict_crack(image):
    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = np.argmax(predictions)

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = predictions[predicted_index] * 100

    return predicted_class, confidence, predictions

st.title("🏗️ Concrete Crack Detection System")

st.write(
    "An AI-powered computer vision application "
    "for detecting cracks in concrete surfaces "
    "using MobileNetV2 transfer learning."
)

st.divider()

col1, col2 = st.columns([1, 1])

with col1:

    st.subheader("Upload Concrete Image")

    uploaded_file = st.file_uploader(
        "Choose a concrete image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Concrete Image",
            use_container_width=True
        )

        analyze = st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        )

    else:
        st.info("Upload an image to begin crack detection.")

        analyze = False

with col2:

    st.subheader("Detection Results")

    if uploaded_file is not None and analyze:

        with st.spinner("Analyzing concrete surface..."):

            predicted_class, confidence, predictions = predict_crack(image)

        if predicted_class == "Crack Detected":

            st.error("⚠️ CRACK DETECTED")

            st.metric(
                "Crack Detection Confidence",
                f"{confidence:.2f}%"
            )

            st.warning(
                "The model has identified visual features "
                "consistent with concrete cracking. "
                "Further inspection is recommended."
            )

        else:

            st.success("✅ NO CRACK DETECTED")

            st.metric(
                "No Crack Confidence",
                f"{confidence:.2f}%"
            )

            st.info(
                "The model did not identify significant "
                "crack features in this image. "
                "This does not guarantee structural safety."
            )

        st.divider()

        st.subheader("Class Probabilities")

        for i, class_name in enumerate(CLASS_NAMES):

            st.write(
                f"**{class_name}:** {predictions[i] * 100:.2f}%"
            )

            st.progress(float(predictions[i]))

        st.divider()

        st.subheader("Prediction Confidence Chart")

        fig, ax = plt.subplots(figsize=(7, 3))

        ax.bar(
            CLASS_NAMES,
            predictions * 100
        )

        ax.set_ylabel("Probability (%)")
        ax.set_ylim(0, 105)
        ax.set_title("Model Prediction Probabilities")

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info(
            "Detection results will appear here "
            "after uploading and analyzing an image."
        )

st.divider()

st.subheader("About the Model")

col1, col2, col3 = st.columns(3)

col1.metric("Architecture", "MobileNetV2")
col2.metric("Input Size", "224 × 224")
col3.metric("Test Accuracy", "99.90%")

st.caption(
    "Developed using TensorFlow, Keras and Streamlit. "
    "Model predictions are intended for preliminary visual "
    "screening, not structural safety certification."
)
