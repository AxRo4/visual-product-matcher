import json
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

# Path to your products.json file
PRODUCTS_PATH = r'C:\Users\dell\OneDrive\Desktop\unthinkable project\data\products.json'

# Load product metadata
with open(PRODUCTS_PATH, 'r') as f:
    products = json.load(f)

# Load CLIP model and processor
model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
model.eval()  # Set model to evaluation mode

# Helper function to extract image embedding
def extract_embedding(image_path):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    return image_features[0].cpu().numpy().tolist()

# Loop through products and compute embeddings
for product in products:
    path = product['local_image_path']
    try:
        embedding = extract_embedding(path)
        product['embedding'] = embedding
    except Exception as e:
        print(f"Failed for {path}: {e}")

# Write updated metadata back to JSON
with open(PRODUCTS_PATH, 'w') as f:
    json.dump(products, f, indent=2)

print("Feature extraction completed and stored in products.json.")
