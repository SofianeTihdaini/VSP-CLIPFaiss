import torch
import clip
import faiss
from PIL import Image, UnidentifiedImageError, ImageOps
import numpy as np
import os
import ollama
import time
import base64
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from io import BytesIO

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model = torch.compile(model)  # CUDA optimization

# Initialize FastAPI application
app = FastAPI()

# Folder containing artwork images
data_folder = "museum_images"

# Load embeddings
image_vectors_path = "image_vectors.npy"
image_paths_path = "image_paths.npy"

if not os.path.exists(image_vectors_path) or not os.path.exists(image_paths_path):
    print("🔄 Génération des embeddings et indexation FAISS...")
    images = []
    image_paths = []

    if not os.path.exists(data_folder):
        raise ValueError(f"Le dossier {data_folder} n'existe pas. Vérifiez le chemin.")

    with torch.no_grad():
        for filename in os.listdir(data_folder):
            if filename.endswith(".jpg") or filename.endswith(".png"):
                img_path = os.path.join(data_folder, filename)
                try:
                    image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                    image_features = model.encode_image(image).cpu().numpy()
                    images.append(image_features)
                    image_paths.append(img_path)
                except Exception as e:
                    print(f"Erreur lors du traitement de {img_path}: {e}")

    if not images:
        raise ValueError("❌ Aucune image valide trouvée dans museum_images/. Vérifiez le dossier.")

    image_vectors = np.vstack(images)
    np.save(image_vectors_path, image_vectors)
    np.save(image_paths_path, np.array(image_paths))
    print("✅ Embeddings sauvegardés avec succès !")
else:
    print("✅ Chargement des embeddings existants...")
    image_vectors = np.load(image_vectors_path, allow_pickle=True)
    image_paths = np.load(image_paths_path, allow_pickle=True)

# Optimisation de FAISS
num_images = image_vectors.shape[0]
num_clusters = min(num_images // 5, 100)

if num_clusters < 1:
    raise ValueError("❌ Pas assez d'images pour entraîner FAISS. Ajoutez plus d'images !")

print(f"📊 Utilisation de {num_clusters} clusters pour l'index FAISS.")

quantizer = faiss.IndexFlatL2(image_vectors.shape[1])
index = faiss.IndexIVFFlat(quantizer, image_vectors.shape[1], num_clusters)
index.train(image_vectors)
index.add(image_vectors)


def search_similar_image(image_path: str, top_k=1):
    """Find the most similar image using FAISS"""
    try:
        print(f"🔍 Attempting to open image: {image_path}")
        image_pil = Image.open(image_path)
        image_pil = ImageOps.exif_transpose(image_pil)  # Correct EXIF orientation
        image_pil = image_pil.convert("RGB")  # Convert to RGB
        print("✅ Image successfully opened.")
    except UnidentifiedImageError as e:
        print(f"❌ PIL error opening image: {e}")
        raise HTTPException(status_code=400, detail=f"Error: Unable to open saved image. {e}")
    except Exception as e:
        print(f"❌ Unexpected error opening image: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error when opening image. {e}")

    query_image = preprocess(image_pil).unsqueeze(0).to(device, dtype=torch.float16)
    with torch.no_grad():
        query_vector = model.encode_image(query_image).cpu().numpy()
    distances, indices = index.search(query_vector, top_k)
    results = [os.path.basename(image_paths[i]).rsplit('.', 1)[0] for j, i in enumerate(indices[0])]
    print(f"results:{results}")
    return results


def get_description(image_name):
    """Retrieve description from corresponding text file"""
    description_folder = "museum_descriptions"
    for filename in os.listdir(description_folder):
        if filename.endswith(".txt") and filename.rsplit('.', 1)[0] in image_name:
            with open(os.path.join(description_folder, filename), "r", encoding="utf-8") as f:
                return f.read()
    return ""


@app.post("/query")
async def query_ollama(image: UploadFile = File(...), question: str = Form(...)):
    """Receive an image and question, return response from Ollama"""
    start_time_total = time.time()
    image_path = "received_image_debug.png"  # Save as PNG to avoid EXIF errors
    try:
        print("📥 Receiving image...")
        image_bytes = await image.read()

        image_pil = Image.open(BytesIO(image_bytes))
        # Correct orientation and convert to RGB
        image_pil = ImageOps.exif_transpose(image_pil)
        image_pil = image_pil.convert("RGB")

        # Properly save as PNG
        image_pil.save(image_path, "PNG")
        print("✅ Image corrected and re-saved as PNG.")

        # Check if file saved correctly
        if not os.path.exists(image_path) or os.path.getsize(image_path) == 0:
            raise HTTPException(status_code=500, detail="Error: Saved image is empty or corrupted.")
    except Exception as e:
        print(f"❌ Unexpected exception during saving: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    # Search for similar image
    similar_images = search_similar_image(image_path)
    if not similar_images:
        raise HTTPException(status_code=404, detail="No similar image found.")

    image_name = similar_images[0]
    description_text = get_description(image_name)

    if not description_text:
        raise HTTPException(status_code=400, detail="Cannot proceed without a description.")

    # Construct prompt for Ollama
    instruction = ("You are a museum guide. Respond concisely and clearly with sophisticated language, "
                   "always prefer paragraph format, listing your examples separated by commas. Your answers "
                   "must emphasize the most important information from the text provided before the question.")
    prompt = f"{description_text}\n\nQuestion: {question}"

    # Send to Ollama
    max_tokens = 200 if "long" in question.lower() else 100
    ollama_start = time.time()
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": prompt}],
    )
    response_time = time.time() - ollama_start

    response_content = response.message.content if hasattr(response, 'message') and hasattr(response.message,
                                                                                            'content') else "Error retrieving response."

    return response.message.content

# Launch API server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
