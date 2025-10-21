import torch
import clip
import faiss
from PIL import Image
import numpy as np
import os
import time
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from fastapi.responses import PlainTextResponse

# --- Configuration de l'API Google Gemini ---
# Assurez-vous que votre clé est correcte
GEMINI_API_KEY = "AIzaSyAawgz_cqcrBXoX417_O9B8isUnbHkhEkY" 

try:
    if not GEMINI_API_KEY or "VOTRE_CLÉ" in GEMINI_API_KEY:
        raise ValueError("❌ Clé API Gemini non configurée.")
    genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    print(e)
    exit()

SYSTEM_INSTRUCTION = (
    "You are a friendly and knowledgeable museum guide. Your tone must be engaging and natural, as if you were speaking directly to a visitor. "
    "Explain the artwork using a single clear, succinct, and interesting sentence per response, do not speak more than one sentence. Avoid complex jargon. "
    "IMPORTANT: Do not use any special formatting characters like asterisks for italics, markdown, bullet points, or newlines (`\\n`). Your entire response must be a single block of clean, plain text, as short as possible but interesting and witty.")

gemini_model = genai.GenerativeModel(
    model_name='gemini-1.5-flash',
    system_instruction=SYSTEM_INSTRUCTION
)

chat_session = {"artwork_name": None, "description": None, "messages": []}

class ChatRequest(BaseModel):
    question: str

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

app = FastAPI()

data_folder = "museum_images"
image_vectors_path = "image_vectors.faiss"
image_paths_path = "image_paths.npy"

if not os.path.exists(image_vectors_path) or not os.path.exists(image_paths_path):
    print("🔄 Génération des embeddings et de l'index FAISS...")
    image_paths = []
    image_vectors_list = []
    
    if not os.path.exists(data_folder):
        raise ValueError(f"Le dossier {data_folder} n'existe pas.")
        
    with torch.no_grad():
        for filename in sorted(os.listdir(data_folder)):
            if filename.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(data_folder, filename)
                try:
                    image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                    image_features = model.encode_image(image)
                    image_vectors_list.append(image_features.cpu().numpy())
                    image_paths.append(img_path)
                except Exception as e:
                    print(f"Erreur de traitement de l'image {img_path}: {e}")

    if not image_vectors_list:
        raise ValueError("❌ Aucune image valide n'a été trouvée pour créer l'index.")
        
    image_vectors = np.vstack(image_vectors_list).astype('float32')
    
    num_images, dim = image_vectors.shape
    num_clusters = min(num_images // 5, 100)
    if num_clusters < 1:
        index = faiss.IndexFlatL2(dim)
    else:
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, num_clusters, faiss.METRIC_L2)

    index.train(image_vectors)
    index.add(image_vectors)
    
    print(f"💾 Sauvegarde de l'index FAISS ({index.ntotal} vecteurs) et des chemins...")
    faiss.write_index(index, image_vectors_path)
    np.save(image_paths_path, np.array(image_paths))

else:
    print("✅ Chargement de l'index FAISS et des chemins d'images...")
    index = faiss.read_index(image_vectors_path)
    image_paths = np.load(image_paths_path, allow_pickle=True)

if isinstance(index, faiss.IndexIVF):
    num_clusters = index.nlist
    index.nprobe = min(32, int(np.sqrt(num_clusters)) + 1)
    print(f"✅ Index FAISS prêt. nprobe={index.nprobe}")

def search_similar_image(image_path: str, top_k=5):
    try:
        image_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur à l'ouverture de l'image : {e}")
        
    query_image = preprocess(image_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        query_vector = model.encode_image(query_image).cpu().numpy().astype('float32')

    distances, indices = index.search(query_vector, top_k)
    
    results = []
    for i, dist in enumerate(distances[0]):
        if indices[0][i] != -1:
            image_name = os.path.basename(image_paths[indices[0][i]]).rsplit('.', 1)[0]
            results.append({"name": image_name, "distance": float(dist)})
            
    return results

def get_description(image_name):
    description_folder = "museum_descriptions"
    for filename in os.listdir(description_folder):
        if filename.endswith(".txt") and os.path.splitext(filename)[0] in image_name:
            with open(os.path.join(description_folder, filename), "r", encoding="utf-8") as f:
                return f.read()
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
        print(f"❌ Erreur API Gemini: {e}")
        response_content = "Désolé, une erreur de communication est survenue."
    print(f"⚡️ Temps de réponse Gemini: {time.time() - gemini_start:.2f}s")
    return response_content

@app.post("/query")
async def query_gemini(image: UploadFile = File(...), question: str = Form(...)):
    global chat_session
    image_path = "received_image_debug.png"
    try:
        content = await image.read()
        if not content:
            raise HTTPException(status_code=400, detail="L'image envoyée est vide.")
        with open(image_path, "wb") as buffer:
            buffer.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la sauvegarde de l'image: {e}")

    similar_images_with_scores = search_similar_image(image_path, top_k=5)
    
    # ### AJOUT : Log des candidats ###
    # Affiche la liste des candidats trouvés dans la console pour le débogage.
    print("\n" + "="*60)
    print("🔍 RÉSULTATS DE LA RECHERCHE (plus la distance est basse, plus c'est similaire)")
    print("-"*60)
    if not similar_images_with_scores:
        print("Aucun candidat trouvé.")
    else:
        for i, candidate in enumerate(similar_images_with_scores):
            print(f"  #{i+1:<2} | Nom: {candidate['name']:<30} | Distance: {candidate['distance']:.4f}")
    print("="*60 + "\n")
    # ### FIN DE L'AJOUT ###

    if not similar_images_with_scores:
        raise HTTPException(status_code=404, detail="Aucune image similaire trouvée dans l'index.")

    best_match = similar_images_with_scores[0]
    image_name = best_match["name"]
    distance = best_match["distance"]
    
    SIMILARITY_THRESHOLD = 50.0 

    print(f"🎯 Meilleur candidat : '{image_name}' avec une distance de : {distance:.2f}")

    if distance > SIMILARITY_THRESHOLD:
        print(f"❌ Rejeté ! Distance ({distance:.2f}) > Seuil ({SIMILARITY_THRESHOLD})")
        raise HTTPException(status_code=404, detail="Aucune œuvre correspondante n'a été trouvée avec un degré de certitude suffisant.")
    
    print(f"✅ Accepté ! '{image_name}' est une correspondance valide.")

    description_text = get_description(image_name)
    if not description_text:
        raise HTTPException(status_code=404, detail="La description pour l'œuvre identifiée est introuvable.")

    chat_session = {"artwork_name": image_name, "description": description_text, "messages": []}
    prompt = f"{description_text}\n\nQuestion: {question}"
    messages = [{"role": "user", "content": prompt}]
    
    response_content = ask_gemini_flash(messages)
    cleaned_response = response_content.replace("*", "").strip()
    
    chat_session["messages"].extend(messages)
    chat_session["messages"].append({"role": "assistant", "content": cleaned_response})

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

    print(f"Question de suivi sur : {chat_session['artwork_name']}")
    return PlainTextResponse(content=cleaned_response)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
