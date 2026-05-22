import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

model=load_model('models/medical_model.h5')
class_names=['COVID', 'Normal', 'Viral Pneumonia']

def predict_image(img):   # receives PIL image

    img = img.resize((200,200))
    img = image.img_to_array(img)
    img = img/255.0
    img = np.expand_dims(img,axis=0)

    prediction = model.predict(img)

    predicted_index = np.argmax(prediction[0])
    predicted_label = class_names[predicted_index]
    confidence = prediction[0][predicted_index]

    return predicted_label, confidence

st.set_page_config(page_title='Medical Diagnoser', layout='centered')

st.title("⚕️AI Medical Diagnoser")
st.subheader("Chest X-ray for diagnosis")

img = None
with st.sidebar:
    st.header("AI Medical Diagnoser")
    st.markdown("--------")
    st.subheader("Model Information")
    st.write("Model: CNN")
    st.write("Input Size: 200 * 200")
    st.write("Classes: 3")

    st.markdown("-------")

    st.subheader("Detection Categories")

    st.write("🟢 Normal")
    st.write("🔴 COVID")
    st.write("🟡 Viral Pneumonia")

    st.subheader("Confidence Guide")

    st.info("""
    90–100% : Very High Confidence
    
    70–89% : High Confidence
    
    50–69% : Moderate Confidence
    
    <50% : Low Confidence
    """)

    st.markdown("---")

    # Image requirements
    st.subheader("Image Requirements")

    st.write("✔ Chest X-ray only")
    st.write("✔ JPG / JPEG / PNG")
    st.write("✔ Clear image quality")
    st.write("✖ Avoid screenshots")

    st.markdown("---")

    st.warning(
        "Educational use only. "
        "Not intended for clinical diagnosis."
    )

# Upload option
uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=['jpg','jpeg','png']
)

# Use uploaded image if available
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded X-Ray', use_container_width=True)


if st.button("Analyze X-Ray"):

    if img is None:
        st.warning("Please upload or capture an image first")

    else:
        with st.spinner("Analyzing Image..."):
            result, confidence = predict_image(img)

            st.success(f"Prediction: {result}")
            st.info(f"Confidence: {confidence*100:.2f}%")