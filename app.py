import streamlit as st
import json
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity

# Load products and embeddings as before
with open('data/products.json', 'r') as f:
    products = json.load(f)
embeddings = np.array([p['embedding'] for p in products])

model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
model.eval()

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
        st.image(result['local_image_path'], width=100)
        st.write(f"**{result['name']}** | Category: {result['category']} | Score: {result['similarity_score']:.3f}")
