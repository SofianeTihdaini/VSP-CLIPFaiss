import torch
import clip
import faiss
from PIL import Image, UnidentifiedImageError, ImageOps
import numpy as np
import os
import time
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
from io import BytesIO
import google.generativeai as genai
from fastapi.responses import StreamingResponse  # <-- NÉCESSAIRE POUR LE STREAMING

# --- Configuration de l'API Google Gemini ---
# Utilise la variable d'environnement, sinon utilise la valeur par défaut.
# Pour la production, il est fortement recommandé de n'utiliser QUE les variables d'environnement.
GEMINI_API_KEY = "AIzaSyAawgz_cqcrBXoX417_O9B8isUnbHkhEkY"

try:
    if not GEMINI_API_KEY or GEMINI_API_KEY == "VOTRE_CLÉ_API_À_METTRE_ICI":
        raise ValueError("❌ Clé API Gemini non configurée. Définissez la variable d'environnement GOOGLE_API_KEY.")
    genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    print(e)
    exit()

# --- Instruction Système Améliorée ---
SYSTEM_INSTRUCTION = (
    "You are a friendly and knowledgeable museum guide. Your tone must be engaging and natural, as if you were speaking directly to a visitor. "
    "Explain the artwork using clear, succinct, and interesting sentences. Avoid complex jargon. "
    "IMPORTANT: Do not use any special formatting characters like asterisks for italics, markdown, bullet points, or newlines (`\\n`). Your entire response must be a single block of clean, plain text.")

# --- Initialisation du Modèle Gemini ---
gemini_model = genai.GenerativeModel(
    model_name='gemini-1.5-flash',
    system_instruction=SYSTEM_INSTRUCTION
)

# --- Gestion de l'état de la conversation ---
chat_session = {
    "artwork_name": None,
    "description": None,
    "messages": []
}


class ChatRequest(BaseModel):
    question: str


# --- Initialisation de FastAPI, CLIP et FAISS (INCHANGÉ) ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model = torch.compile(model)
app = FastAPI()

data_folder = "museum_images"
image_vectors_path = "image_vectors.npy"
image_paths_path = "image_paths.npy"

if not os.path.exists(image_vectors_path) or not os.path.exists(image_paths_path):
    print("🔄 Génération des embeddings et indexation FAISS...")
    images, image_paths = [], []
    if not os.path.exists(data_folder): raise ValueError(f"Le dossier {data_folder} n'existe pas.")
    with torch.no_grad():
        for filename in os.listdir(data_folder):
            if filename.endswith((".jpg", ".png")):
                img_path = os.path.join(data_folder, filename)
                try:
                    image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                    images.append(model.encode_image(image).cpu().numpy())
                    image_paths.append(img_path)
                except Exception as e:
                    print(f"Erreur lors du traitement de {img_path}: {e}")
    if not images: raise ValueError("❌ Aucune image valide trouvée.")
    image_vectors = np.vstack(images)
    np.save(image_vectors_path, image_vectors);
    np.save(image_paths_path, np.array(image_paths))
    print("✅ Embeddings sauvegardés !")
else:
    print("✅ Chargement des embeddings existants...")
    image_vectors = np.load(image_vectors_path, allow_pickle=True)
    image_paths = np.load(image_paths_path, allow_pickle=True)

num_images = image_vectors.shape[0];
num_clusters = min(num_images // 5, 100)
if num_clusters < 1: raise ValueError("❌ Pas assez d'images pour entraîner FAISS.")
print(f"📊 Utilisation de {num_clusters} clusters pour l'index FAISS.")
quantizer = faiss.IndexFlatL2(image_vectors.shape[1])
index = faiss.IndexIVFFlat(quantizer, image_vectors.shape[1], num_clusters)
index.train(image_vectors);
index.add(image_vectors)


# --- Fonctions Utilitaires (INCHANGÉ) ---
def search_similar_image(image_path: str, top_k=1):
    try:
        image_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error opening image: {e}")
    query_image = preprocess(image_pil).unsqueeze(0).to(device, dtype=torch.float16)
    with torch.no_grad():
        query_vector = model.encode_image(query_image).cpu().numpy()
    _, indices = index.search(query_vector, top_k)
    return [os.path.basename(image_paths[i]).rsplit('.', 1)[0] for i in indices[0]]


def get_description(image_name):
    description_folder = "museum_descriptions"
    for filename in os.listdir(description_folder):
        if filename.endswith(".txt") and filename.rsplit('.', 1)[0] in image_name:
            with open(os.path.join(description_folder, filename), "r", encoding="utf-8") as f: return f.read()
    return ""


# --- NOUVELLE FONCTION DE STREAMING ---
def ask_gemini_flash_stream(messages):
    """
    Appelle l'API Gemini et produit les morceaux de réponse (`chunks`) au fur et à mesure.
    C'est un générateur Python.
    """
    history_for_gemini = [
        {"role": msg["role"] if msg["role"] != "assistant" else "model", "parts": [msg["content"]]}
        for msg in messages if msg["role"] != "system"
    ]
    try:
        chat = gemini_model.start_chat(history=history_for_gemini[:-1])
        # On utilise stream=True pour activer le streaming
        response_stream = chat.send_message(history_for_gemini[-1]["parts"][0], stream=True)

        for chunk in response_stream:
            # On nettoie chaque morceau de texte et on le produit
            cleaned_chunk = chunk.text.replace("*", "")
            yield cleaned_chunk

    except Exception as e:
        print(f"❌ Erreur API Gemini: {e}")
        yield "Désolé, une erreur est survenue lors de la communication avec l'IA."


# --- ENDPOINTS FASTAPI MODIFIÉS POUR LE STREAMING ---
@app.post("/query")
async def query_gemini(image: UploadFile = File(...), question: str = Form(...)):
    global chat_session
    image_path = "received_image_debug.png"
    try:
        with open(image_path, "wb") as buffer:
            buffer.write(await image.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving image: {e}")

    similar_images = search_similar_image(image_path)
    if not similar_images: raise HTTPException(status_code=404, detail="No similar image found.")

    image_name = similar_images[0]
    description_text = get_description(image_name)
    if not description_text: raise HTTPException(status_code=400, detail="Cannot proceed without description.")

    chat_session = {"artwork_name": image_name, "description": description_text, "messages": []}
    prompt = f"{description_text}\n\nQuestion: {question}"
    messages = [{"role": "user", "content": prompt}]

    # On met à jour l'historique de la conversation avant d'initier le stream
    chat_session["messages"].extend(messages)

    print(f"Artwork identified: {image_name}")
    # On retourne une StreamingResponse qui va consommer notre générateur
    return StreamingResponse(ask_gemini_flash_stream(messages), media_type="text/plain")


@app.post("/chat")
async def followup_chat(req: ChatRequest):
    global chat_session
    if not chat_session.get("artwork_name"):
        raise HTTPException(status_code=400, detail="No active conversation.")

    chat_session["messages"].append({"role": "user", "content": req.question})

    print(f"Follow-up question about: {chat_session['artwork_name']}")
    # On retourne une StreamingResponse ici aussi
    return StreamingResponse(ask_gemini_flash_stream(chat_session["messages"]), media_type="text/plain")


# --- Lancement du serveur (INCHANGÉ) ---
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)