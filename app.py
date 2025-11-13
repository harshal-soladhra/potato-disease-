import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# Load the trained CNN model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('my_model.h5')
    return model

model = load_model()

# Class names based on your model's training
class_names = ['Potato_Early_Blight', 'Potato_Late_Blight', 'Potato_Healthy']

def predict(model, img):
    img = img.resize((256, 256))  # Resize based on your model's input size
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create a batch

    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)

    return predicted_class, confidence

# Streamlit app frontend
st.title("🥔 Potato Plant Disease Detection")
st.subheader("Upload a potato leaf image or provide an image URL to detect the disease")

# File uploader
uploaded_file = st.file_uploader("📁 Upload an image...", type=["jpg", "jpeg", "png"])

# Image URL input
img_url = st.text_input("🔗 Or enter an image URL:")

image = None

# Handle uploaded file
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

# Handle image URL
elif img_url:
    try:
        response = requests.get(img_url)
        image = Image.open(BytesIO(response.content))
        st.image(image, caption='Image from URL', use_column_width=True)
    except:
        st.error("❌ Could not load image from the provided URL.")

# Prediction
if image is not None:
    st.write("🔍 Classifying...")
    predicted_class, confidence = predict(model, image)

    st.write(f"### 🎯 Prediction: {predicted_class}")
    st.write(f"### 💯 Confidence: {confidence}%")

    if predicted_class == 'Potato_Healthy':
        st.success("✅ Your plant is healthy! Keep up the good work.")
    elif predicted_class == 'Potato_Early_Blight':
        st.warning("⚠️ Early Blight detected! Consider applying proper fungicides.")
    elif predicted_class == 'Potato_Late_Blight':
        st.error("❌ Late Blight detected! Take immediate action to save your crop.")
