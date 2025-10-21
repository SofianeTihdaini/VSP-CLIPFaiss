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
from fastapi.responses import PlainTextResponse  # <-- AJOUTÉ

# --- Configuration de l'API Google Gemini ---
# Mettez votre clé API ici si vous le souhaitez, sinon utilisez les variables d'environnement
GEMINI_API_KEY = "AIzaSyAawgz_cqcrBXoX417_O9B8isUnbHkhEkY"

try:
    if not GEMINI_API_KEY or GEMINI_API_KEY == "VOTRE_CLÉ_API_À_METTRE_ICI":
        raise ValueError("❌ Clé API Gemini non configurée.")
    genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    print(e)
    exit()

# NOUVELLE INSTRUCTION (plus naturelle et stricte sur le format)
SYSTEM_INSTRUCTION = (
    "You are a friendly and knowledgeable museum guide. Your tone must be engaging and natural, as if you were speaking directly to a visitor. "
    "Explain the artwork using a single clear, succinct, and interesting sentence per response, do not speak more than one sentence. Avoid complex jargon. "
    "IMPORTANT: Do not use any special formatting characters like asterisks for italics, markdown, bullet points, or newlines (`\\n`). Your entire response must be a single block of clean, plain text, as short as possible but interesting and witty.")

# Initialisation du modèle Gemini Flash
gemini_model = genai.GenerativeModel(
    model_name='gemini-2.0-flash',
    system_instruction=SYSTEM_INSTRUCTION
)

# --- Le reste du script (logique CLIP, FAISS, etc.) reste inchangé ---
# ... (collez ici tout votre code de chargement de modèle, faiss, etc.)
# --- Gestion de l'état de la conversation ---
chat_session = {"artwork_name": None, "description": None, "messages": []}


class ChatRequest(BaseModel): question: str


device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model = torch.compile(model)
app = FastAPI()
data_folder = "museum_images"
image_vectors_path = "image_vectors.npy"
image_paths_path = "image_paths.npy"
if not os.path.exists(image_vectors_path) or not os.path.exists(image_paths_path):
    print("🔄 Génération des embeddings...")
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
                    print(f"Erreur: {e}")
    if not images: raise ValueError("❌ Aucune image valide trouvée.")
    image_vectors = np.vstack(images)
    np.save(image_vectors_path, image_vectors);
    np.save(image_paths_path, np.array(image_paths))
else:
    print("✅ Chargement des embeddings...")
    image_vectors = np.load(image_vectors_path, allow_pickle=True)
    image_paths = np.load(image_paths_path, allow_pickle=True)
num_images = image_vectors.shape[0];
num_clusters = min(num_images // 5, 100)
if num_clusters < 1: raise ValueError("❌ Pas assez d'images.")
quantizer = faiss.IndexFlatL2(image_vectors.shape[1])
index = faiss.IndexIVFFlat(quantizer, image_vectors.shape[1], num_clusters)
index.train(image_vectors);
index.add(image_vectors)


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


def ask_gemini_flash(messages):
    gemini_start = time.time()
    history_for_gemini = [{"role": msg["role"] if msg["role"] != "assistant" else "model", "parts": [msg["content"]]}
                          for msg in messages if msg["role"] != "system"]
    try:
        chat = gemini_model.start_chat(history=history_for_gemini[:-1])
        response = chat.send_message(history_for_gemini[-1]["parts"][0])
        response_content = response.text
    except Exception as e:
        print(f"❌ Erreur API Gemini: {e}");
        response_content = "Désolé, une erreur est survenue."
    print(f"⚡️ Gemini Flash response time: {time.time() - gemini_start:.2f}s")
    return response_content


# --- Endpoints FastAPI (MODIFIÉS) ---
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

    response_content = ask_gemini_flash(messages)

    # Nettoyage de la réponse et retour en texte brut
    cleaned_response = response_content.replace("*", "").strip()

    chat_session["messages"].extend(messages)
    chat_session["messages"].append({"role": "assistant", "content": cleaned_response})

    print(f"Artwork identified: {image_name}")
    return PlainTextResponse(content=cleaned_response)


@app.post("/chat")
async def followup_chat(req: ChatRequest):
    global chat_session
    if not chat_session.get("artwork_name"):
        raise HTTPException(status_code=400, detail="No active conversation.")

    chat_session["messages"].append({"role": "user", "content": req.question})
    response_content = ask_gemini_flash(chat_session["messages"])

    # Nettoyage de la réponse et retour en texte brut
    cleaned_response = response_content.replace("*", "").strip()

    chat_session["messages"].append({"role": "assistant", "content": cleaned_response})

    print(f"Follow-up question about: {chat_session['artwork_name']}")
    return PlainTextResponse(content=cleaned_response)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)