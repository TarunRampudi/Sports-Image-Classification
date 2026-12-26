
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json

from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AI Sports Classifier",
    page_icon="🏆",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        BASE_DIR / "sports_cnn.keras",
        compile=False
    )

model = load_model()

# Load class names
with open(BASE_DIR / "classes.json", "r") as file:
    classes = json.load(file)

# Get image size from model
img_height = model.input_shape[1]
img_width = model.input_shape[2]

# Prediction function
def predict_image(img):

    # Convert image to RGB
    img = img.convert("RGB")

    # Resize image
    img = img.resize((img_width, img_height))

    # Convert image into array
    img_array = np.array(img, dtype=np.float32)

    # Normalize pixel values
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict image
    predictions = model.predict(
        img_array, verbose=0
    )[0]

    return predictions


# Application title
st.title("🏆 AI Sports Image Classifier")

st.write(
    "Upload a sports image and let the CNN model "
    "identify the sport."
)

st.divider()

# Sidebar
st.sidebar.title("About Project")

st.sidebar.write("Algorithm: CNN")
st.sidebar.write("Framework: TensorFlow & Keras")
st.sidebar.write(f"Total Classes: {len(classes)}")
st.sidebar.write(f"Image Size: {img_height} × {img_width}")
st.sidebar.write("Developed by Tarun Rampudi")

with st.sidebar.expander("View All Sports Classes"):
    for i, name in enumerate(classes):
        st.write(f"{i + 1}. {name.title()}")

# Upload image
uploaded_file = st.file_uploader(
    "Upload a sports image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file)

    st.image(
        img,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Predict Sport", type="primary"):

        with st.spinner("Analyzing image..."):

            predictions = predict_image(img)

            class_id = np.argmax(predictions)

            predicted_class = classes[class_id]

            confidence = predictions[class_id] * 100

        st.success("Prediction Completed!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Sport",
            predicted_class.title()
        )

        col2.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(float(predictions[class_id]))

        # Top 5 predictions
        st.subheader("Top 5 Predictions")

        top5 = np.argsort(predictions)[-5:][::-1]

        results = pd.DataFrame({
            "Sport": [
                classes[i].title() for i in top5
            ],
            "Confidence (%)": [
                float(predictions[i] * 100)
                for i in top5
            ]
        })

        st.dataframe(
            results,
            hide_index=True,
            use_container_width=True
        )

        st.bar_chart(
            results.set_index("Sport"),
            horizontal=True
        )

st.divider()

st.caption(
    "100 Sports Image Classification | "
    "Deep Learning Project"
)
