import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import json
from huggingface_hub import InferenceClient

st.set_page_config(page_title="Plant Disease Detector", layout="centered")

with st.sidebar:
    st.header("About This App")
    st.write("""
    This app uses a deep learning model (EfficientNetB0, transfer learning)
    to detect plant diseases from leaf images across 3 crops: Apple, Potato, and Tomato.

    Once a disease is detected, treatment recommendations are generated using
    a Hugging Face Large Language Model (Qwen2.5-7B-Instruct).
    """)
    st.write("**Supported Crops:** Apple, Potato, Tomato")
    st.write("**Model Accuracy:** 96.29% (validation)")
    st.write("---")
    st.caption("Built as part of a Data Science capstone project.")

st.title("🌿 AI-Powered Plant Disease Detection")
st.write("Upload a leaf image to detect disease and get treatment recommendations.")

# Class labels - must match the exact order from training (alphabetical, as flow_from_directory sorts them)
class_labels = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

@st.cache_resource
def load_disease_model():
    model = load_model('models/efficientnet_best.h5')
    return model

model = load_disease_model()

@st.cache_data
def load_cached_recommendations():
    with open('data/llm_recommendations.json', 'r') as f:
        return json.load(f)

cached_recommendations = load_cached_recommendations()

client = InferenceClient(token=st.secrets["HF_TOKEN"])

uploaded_file = st.file_uploader("Upload a leaf image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_labels[predicted_index]
    confidence = predictions[0][predicted_index] * 100

    st.subheader("Prediction Result")
    st.write(f"**Disease:** {predicted_class.replace('___', ' - ').replace('_', ' ')}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.subheader("Treatment Recommendation")

    disease_display_name = predicted_class.replace('___', ' ').replace('_', ' ').title()

    if 'healthy' in predicted_class.lower():
        st.success("✅ This leaf appears healthy! No treatment needed. Keep up the good care.")
    else:

        with st.spinner("Fetching treatment recommendation..."):
            if disease_display_name in cached_recommendations and cached_recommendations[disease_display_name]:
                recommendation = cached_recommendations[disease_display_name]
                st.info("Recommendation retrieved from cache.")
            else:
                try:
                    prompt = f"""Disease: {disease_display_name}

Provide:
1. Disease Overview
2. Symptoms
3. Causes
4. Recommended Treatment
5. Prevention Tips

Keep the explanation farmer-friendly and simple."""

                    response = client.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        model="Qwen/Qwen2.5-7B-Instruct",
                        max_tokens=500
                    )
                    recommendation = response.choices[0].message.content
                    st.info("Recommendation generated live via Hugging Face API.")
                except Exception as e:
                    recommendation = "⚠️ Treatment recommendation temporarily unavailable (API quota reached or connection issue). Please try again later."

        st.write(recommendation)
