import streamlit as st
import json
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity
import os

# Load products and embeddings
with open('data/products.json', 'r') as f:
    products = json.load(f)
embeddings = np.array([p['embedding'] for p in products])

# Load CLIP model and processor
@st.cache_resource
def load_model():
    model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
    processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    model.eval()
    return model, processor

model, processor = load_model()

def extract_embedding(image):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    return image_features[0].cpu().numpy()

def find_similar_products(query_image, top_k=5):
    query_embedding = extract_embedding(query_image).reshape(1, -1)
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [products[i] | {'similarity_score': float(similarities[i])} for i in top_indices]

st.title("Visual Product Matcher")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file is not None:
    image = Image.open(file).convert('RGB')
    st.image(image, caption="Query Image", use_column_width=True)
    with st.spinner('Searching for similar products...'):
        results = find_similar_products(image, top_k=5)
    st.header("Top Matches")
    for result in results:
        # Use the correct path for images
        img_path = result['local_image_path']
        if os.path.exists(img_path):
            st.image(img_path, width=100)
        else:
            st.write(f"Image not found: {img_path}")
        st.write(f"**{result['name']}** | Category: {result['category']} | Score: {result['similarity_score']:.3f}")
