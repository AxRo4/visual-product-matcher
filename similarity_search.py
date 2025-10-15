import json
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity

# Path to your products.json file
PRODUCTS_PATH = r'C:\Users\dell\OneDrive\Desktop\unthinkable project\data\products.json'

# Load product metadata
with open(PRODUCTS_PATH, 'r') as f:
    products = json.load(f)

# Build matrix of all product embeddings
embeddings = np.array([p['embedding'] for p in products])

# Load CLIP model and processor
model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
model.eval()

def extract_embedding(image_path):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    return image_features[0].cpu().numpy()

def find_similar_products(query_image_path, top_k=5):
    query_embedding = extract_embedding(query_image_path).reshape(1, -1)
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [products[i] | {'similarity_score': float(similarities[i])} for i in top_indices]

# Example usage
if __name__ == "__main__":
    query_path = input("Enter path to query image: ")
    results = find_similar_products(query_path, top_k=5)
    for r in results:
        print(f"Name: {r['name']}, Score: {r['similarity_score']:.3f}, Path: {r['local_image_path']}")
