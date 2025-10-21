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
from pydantic import BaseModel
from io import BytesIO

# --- Gestion de l'état de la conversation ---
# Dictionnaire simple pour stocker le contexte de la dernière conversation.
# Pour une application multi-utilisateurs, il faudrait un système de session plus robuste (ex: avec des IDs de session).
chat_session = {
    "artwork_name": None,
    "description": None,
    "messages": []
}


# Modèle Pydantic pour valider la requête de chat
class ChatRequest(BaseModel):
    question: str


# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model = torch.compile(model)  # CUDA optimization

# Initialize FastAPI application
app = FastAPI()

# Folder containing artwork images
data_folder = "museum_images"

# Load embeddings (le reste de votre code de chargement et d'indexation FAISS reste inchangé)
# ... (votre code de chargement et d'indexation FAISS ici) ...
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
        image_pil = ImageOps.exif_transpose(image_pil)
        image_pil = image_pil.convert("RGB")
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

client = ollama.Client()

def ask_ollama(messages):
    """Helper function to call Ollama with a list of messages."""
    ollama_start = time.time()
    response = client.chat(model="mistral", messages=messages)
    response_time = time.time() - ollama_start
    print(f"Ollama response time: {response_time:.2f}s")
    return response.get('message', {}).get('content', "Error retrieving response.")


@app.post("/query")
async def query_ollama(image: UploadFile = File(...), question: str = Form(...)):
    """
    Receive an image and a question.
    This endpoint INITIATES a new conversation.
    """
    global chat_session
    print("--- INITIATING NEW CONVERSATION ---")

    # ... (votre code de sauvegarde d'image reste le même)
    image_path = "received_image_debug.png"
    try:
        image_bytes = await image.read()
        image_pil = Image.open(BytesIO(image_bytes))
        image_pil = ImageOps.exif_transpose(image_pil)
        image_pil = image_pil.convert("RGB")
        image_pil.save(image_path, "PNG")
        if not os.path.exists(image_path) or os.path.getsize(image_path) == 0:
            raise HTTPException(status_code=500, detail="Error: Saved image is empty or corrupted.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

    similar_images = search_similar_image(image_path)
    if not similar_images:
        raise HTTPException(status_code=404, detail="No similar image found.")

    image_name = similar_images[0]
    description_text = get_description(image_name)

    if not description_text:
        raise HTTPException(status_code=400, detail="Cannot proceed without a description.")

    # Reset and initialize the chat session
    chat_session = {
        "artwork_name": image_name,
        "description": description_text,
        "messages": []
    }

    instruction = ("You are a museum guide. Respond concisely and clearly with sophisticated language, "
                   "always prefer paragraph format, listing your examples separated by commas. Your answers "
                   "must emphasize the most important information from the text provided before the question.")

    prompt = f"{description_text}\n\nQuestion: {question}"

    # Prepare messages for Ollama
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": prompt}
    ]

    response_content = ask_ollama(messages)

    # Save the conversation history
    chat_session["messages"].extend(messages)
    chat_session["messages"].append({"role": "assistant", "content": response_content})

    print(f"Artwork identified: {image_name}")
    return response_content


@app.post("/chat")
async def followup_chat(req: ChatRequest):
    """
    Receive a follow-up question for the CURRENT conversation.
    """
    global chat_session
    print("--- CONTINUING CONVERSATION ---")

    if not chat_session.get("artwork_name"):
        raise HTTPException(status_code=400, detail="No active conversation. Please send an image first via /query.")

    # Add the user's new question to the history
    chat_session["messages"].append({"role": "user", "content": req.question})

    # Send the entire history to Ollama
    response_content = ask_ollama(chat_session["messages"])

    # Save the assistant's response
    chat_session["messages"].append({"role": "assistant", "content": response_content})

    print(f"Follow-up question about: {chat_session['artwork_name']}")
    return response_content


# Launch API server
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)