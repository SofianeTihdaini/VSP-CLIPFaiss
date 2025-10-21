import torch
import clip
from PIL import Image, UnidentifiedImageError, ImageOps
import numpy as np
import os
import time
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from fastapi.responses import PlainTextResponse
import torchvision.transforms as T # <-- IMPORT NÉCESSAIRE POUR L'AUGMENTATION

# --- Configuration de l'API Google Gemini ---
# Assurez-vous que votre clé API est définie ici ou dans vos variables d'environnement
GEMINI_API_KEY = "AIzaSyAawgz_cqcrBXoX417_O9B8isUnbHkhEkY" 

try:
    if not GEMINI_API_KEY or GEMINI_API_KEY == "VOTRE_CLÉ_API_GOOGLE_ICI":
        raise ValueError("❌ Clé API Gemini non configurée. Veuillez la renseigner.")
    genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    print(e)
    exit()

# Instruction système pour le modèle Gemini
SYSTEM_INSTRUCTION = (
    "You are a friendly and knowledgeable museum guide. Your tone must be engaging and natural, as if you were speaking directly to a visitor. "
    "Explain the artwork using a single clear, succinct, and interesting sentence per response, do not speak more than one sentence. Avoid complex jargon. "
    "IMPORTANT: Do not use any special formatting characters like asterisks for italics, markdown, bullet points, or newlines (`\\n`). Your entire response must be a single block of clean, plain text, as short as possible but interesting and witty.")

# Initialisation du modèle Gemini
gemini_model = genai.GenerativeModel(
    model_name='gemini-2.0-flash',
    system_instruction=SYSTEM_INSTRUCTION
)

# Gestion de la session de chat
chat_session = {"artwork_name": None, "description": None, "messages": []}

class ChatRequest(BaseModel):
    question: str

# --- Initialisation de CLIP et FastAPI ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Utilisation du device : {device}")

# Pour une meilleure performance, vous pouvez essayer "ViT-L/14" si vous avez assez de VRAM
model, preprocess = clip.load("ViT-B/32", device=device)
model = torch.compile(model)
app = FastAPI()

# --- Génération/Chargement des Embeddings avec AUGMENTATION DE DONNÉES ---
data_folder = "museum_images"
# Nouveaux noms pour les fichiers cache pour ne pas confondre avec l'ancienne version
image_vectors_path = "image_vectors_augmented.npy"
image_paths_path = "image_paths_augmented.npy"

# NOUVEAU : Pipeline de transformations pour simuler des photos d'écran
data_augmentation_transform = T.Compose([
    T.RandomPerspective(distortion_scale=0.2, p=0.8),
    T.RandomRotation(degrees=10),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    T.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
])

if not os.path.exists(image_vectors_path) or not os.path.exists(image_paths_path):
    print("🔄 Génération des embeddings avec AUGMENTATION DE DONNÉES (cela peut prendre un moment)...")
    augmented_embeddings = []
    augmented_paths = []
    
    if not os.path.exists(data_folder): raise ValueError(f"Le dossier '{data_folder}' n'existe pas.")
    
    # Nombre de variations à créer pour chaque image de référence
    NUM_AUGMENTATIONS_PER_IMAGE = 25 # Vous pouvez augmenter ce nombre à 30 ou 40 pour plus de robustesse

    with torch.no_grad():
        for filename in sorted(os.listdir(data_folder)):
            if filename.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(data_folder, filename)
                try:
                    original_image = Image.open(img_path).convert("RGB")
                    
                    print(f"  -> Augmentation de '{filename}'...")

                    # 1. Ajouter la version originale, non modifiée, qui est très importante
                    image_preprocessed = preprocess(original_image).unsqueeze(0).to(device)
                    image_features = model.encode_image(image_preprocessed)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    augmented_embeddings.append(image_features.cpu().numpy())
                    augmented_paths.append(img_path)

                    # 2. Ajouter les versions augmentées
                    for i in range(NUM_AUGMENTATIONS_PER_IMAGE):
                        augmented_image = data_augmentation_transform(original_image)
                        image_preprocessed = preprocess(augmented_image).unsqueeze(0).to(device)
                        image_features = model.encode_image(image_preprocessed)
                        image_features /= image_features.norm(dim=-1, keepdim=True)
                        augmented_embeddings.append(image_features.cpu().numpy())
                        augmented_paths.append(img_path) # Le chemin pointe toujours vers l'original

                except Exception as e:
                    print(f"❌ Erreur de traitement de l'image {img_path}: {e}")
    
    if not augmented_embeddings: raise ValueError("❌ Aucune image valide n'a été trouvée pour générer les embeddings.")
    
    image_vectors = np.vstack(augmented_embeddings)
    image_paths = np.array(augmented_paths)
    
    np.save(image_vectors_path, image_vectors)
    np.save(image_paths_path, image_paths)
else:
    print("✅ Chargement des embeddings augmentés pré-calculés...")
    image_vectors = np.load(image_vectors_path, allow_pickle=True)
    image_paths = np.load(image_paths_path, allow_pickle=True)

print(f"✅ {len(image_vectors)} vecteurs (avec augmentation) chargés pour {len(np.unique(image_paths))} images uniques.")


# --- Fonctions de Recherche et d'Interaction ---

def preprocess_query_image(image_pil: Image.Image):
    """ Prétraite l'image de la requête pour la rendre plus robuste. """
    # Recadre l'image au centre pour enlever les bords de l'écran, tout en gardant le ratio
    processed_img = ImageOps.fit(image_pil, (224, 224), Image.Resampling.LANCZOS)
    return preprocess(processed_img)

def search_similar_image_exact(image_path: str):
    """ Recherche l'image la plus similaire en utilisant la similarité cosinus. """
    try:
        query_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur à l'ouverture de l'image de requête : {e}")

    query_preprocessed = preprocess_query_image(query_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        query_vector = model.encode_image(query_preprocessed)
        query_vector /= query_vector.norm(dim=-1, keepdim=True)
    
    query_vector_np = query_vector.cpu().numpy()
    similarities = (query_vector_np @ image_vectors.T).flatten()

    # Débogage : Affiche les 3 meilleurs scores
    top_3_indices = np.argsort(similarities)[-3:][::-1]
    print("\n--- Top 3 des correspondances ---")
    for i in top_3_indices:
        path = os.path.basename(image_paths[i])
        score = similarities[i]
        print(f"Score: {score:.4f} -> Image: {path}")
    print("-----------------------------\n")

    best_match_index = np.argmax(similarities)
    best_score = similarities[best_match_index]
    
    CONFIDENCE_THRESHOLD = 0.25
    if best_score < CONFIDENCE_THRESHOLD:
        print(f"⚠️ Score de confiance trop faible ({best_score:.2f}). L'image pourrait ne pas correspondre.")
        return None

    best_match_path = image_paths[best_match_index]
    return os.path.basename(best_match_path).rsplit('.', 1)[0]

def get_description(image_name):
    """ Récupère la description textuelle associée à une image. """
    description_folder = "museum_descriptions"
    if not os.path.exists(description_folder): return ""
    for filename in os.listdir(description_folder):
        if filename.endswith(".txt") and filename.rsplit('.', 1)[0] in image_name:
            with open(os.path.join(description_folder, filename), "r", encoding="utf-8") as f:
                return f.read()
    return ""

def ask_gemini_flash(messages):
    """ Envoie une requête à l'API Gemini. """
    gemini_start = time.time()
    history_for_gemini = [{"role": msg["role"] if msg["role"] != "assistant" else "model", "parts": [msg["content"]]}
                          for msg in messages if msg["role"] != "system"]
    try:
        chat = gemini_model.start_chat(history=history_for_gemini[:-1])
        response = chat.send_message(history_for_gemini[-1]["parts"][0])
        response_content = response.text
    except Exception as e:
        print(f"❌ Erreur API Gemini: {e}")
        response_content = "Désolé, une erreur est survenue lors de la communication avec l'assistant."
    print(f"⚡️ Gemini Flash response time: {time.time() - gemini_start:.2f}s")
    return response_content

# --- Endpoints FastAPI ---

@app.post("/query")
async def query_gemini(image: UploadFile = File(...), question: str = Form(...)):
    global chat_session
    image_path = "received_image_query.png" # Nom de fichier plus clair
    try:
        with open(image_path, "wb") as buffer:
            buffer.write(await image.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la sauvegarde de l'image : {e}")

    image_name = search_similar_image_exact(image_path)
    
    if not image_name: 
        raise HTTPException(status_code=404, detail="Aucune image similaire trouvée avec un score de confiance suffisant.")

    description_text = get_description(image_name)
    if not description_text:
        raise HTTPException(status_code=404, detail=f"Description non trouvée pour l'œuvre : {image_name}")

    chat_session = {"artwork_name": image_name, "description": description_text, "messages": []}
    prompt = f"{description_text}\n\nQuestion: {question}"
    messages = [{"role": "user", "content": prompt}]

    response_content = ask_gemini_flash(messages)
    cleaned_response = response_content.replace("*", "").strip()

    chat_session["messages"].extend(messages)
    chat_session["messages"].append({"role": "assistant", "content": cleaned_response})

    print(f"✅ Œuvre identifiée : {image_name}")
    return PlainTextResponse(content=cleaned_response)

@app.post("/chat")
async def followup_chat(req: ChatRequest):
    global chat_session
    if not chat_session.get("artwork_name"):
        raise HTTPException(status_code=400, detail="Aucune conversation active. Veuillez d'abord identifier une œuvre.")

    chat_session["messages"].append({"role": "user", "content": req.question})
    response_content = ask_gemini_flash(chat_session["messages"])
    cleaned_response = response_content.replace("*", "").strip()
    chat_session["messages"].append({"role": "assistant", "content": cleaned_response})
    
    print(f"Question de suivi à propos de : {chat_session['artwork_name']}")
    return PlainTextResponse(content=cleaned_response)

# --- Démarrage du serveur ---
if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Démarrage du serveur sur http://0.0.0.0:8000")
    print("Utilisez l'endpoint POST /query pour identifier une image.")
    print("Utilisez l'endpoint POST /chat pour poser des questions de suivi.")
    uvicorn.run(app, host="0.0.0.0", port=8000)
