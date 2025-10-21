import torch
import clip
import faiss
from PIL import Image, UnidentifiedImageError, ImageOps
import numpy as np
import os
import ollama
import time
import base64
import io
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from io import BytesIO

# Charger le modèle CLIP
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model = torch.compile(model)  # Optimisation CUDA

# Initialiser l'API FastAPI
app = FastAPI()

# Dossier contenant les images d'œuvres d'art
data_folder = "museum_images"

# Charger les embeddings
image_vectors_path = "image_vectors.npy"
image_paths_path = "image_paths.npy"

if os.path.exists(image_vectors_path) and os.path.exists(image_paths_path):
    print("✅ Chargement des embeddings existants...")
    image_vectors = np.load(image_vectors_path, allow_pickle=True)
    image_paths = np.load(image_paths_path, allow_pickle=True)
else:
    raise ValueError("❌ Embeddings non trouvés. Exécutez l'indexation des images avant de démarrer le serveur.")

# Optimisation de FAISS
num_clusters = min(image_vectors.shape[0] // 5, 100)
if num_clusters < 1:
    raise ValueError("❌ Pas assez d'images pour entraîner FAISS. Ajoutez plus d'images !")

print(f"📊 Utilisation de {num_clusters} clusters pour l'index FAISS.")
quantizer = faiss.IndexFlatL2(image_vectors.shape[1])
index = faiss.IndexIVFFlat(quantizer, image_vectors.shape[1], num_clusters)
index.train(image_vectors)
index.add(image_vectors)


def process_image(image_bytes: bytes, image_path: str):
    """ Traite et sauvegarde l'image correctement en forçant une conversion OpenCV."""
    try:
        print(f"📏 Taille de l'image reçue : {len(image_bytes)} octets")

        # Sauvegarder l'image brute reçue
        raw_image_path = "received_image_raw.jpg"
        with open(raw_image_path, "wb") as raw_file:
            raw_file.write(image_bytes)
        print(f"📄 Données brutes de l'image sauvegardées dans {raw_image_path}")

        # Attendre que le fichier soit complètement écrit
        time.sleep(0.5)

        # Lire l'image avec OpenCV pour la convertir correctement
        nparr = np.frombuffer(image_bytes, np.uint8)
        image_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image_cv is None:
            raise HTTPException(status_code=400, detail="Erreur : OpenCV n'a pas pu décoder l'image.")

        # Réenregistrer proprement en JPG
        fixed_jpg_path = "fixed_image.jpg"
        cv2.imwrite(fixed_jpg_path, image_cv, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
        print(f"✅ Image corrigée avec OpenCV et sauvegardée sous {fixed_jpg_path}.")

        # Essayer d'ouvrir cette image avec PIL
        try:
            with Image.open(fixed_jpg_path) as image_pil:
                image_pil = ImageOps.exif_transpose(image_pil)  # Corriger l'orientation EXIF
                image_pil = image_pil.convert("RGB")  # Convertir en RGB
                image_pil.save(image_path, "PNG")
                print(f"✅ Image correctement traitée et sauvegardée sous {image_path}.")
        except UnidentifiedImageError:
            print("❌ Image non reconnue par PIL après sauvegarde en JPG.")
            raise HTTPException(status_code=400, detail="Erreur : Impossible d'ouvrir l'image après sauvegarde en JPG.")
    except Exception as e:
        print(f"❌ Erreur inattendue lors du traitement de l'image: {e}")
        raise HTTPException(status_code=500, detail="Erreur interne du serveur lors du traitement de l'image.")


@app.post("/query")
async def query_ollama(image: UploadFile = File(...), question: str = Form(...)):
    """ Reçoit une image et une question, les traite correctement, puis retourne la réponse d'Ollama """
    start_time_total = time.time()
    image_path = "received_image_debug.png"  # Enregistrer en PNG pour éviter les erreurs EXIF
    question_path = "received_question.txt"  # Enregistrer la question pour debug

    try:
        print("📥 Réception de l'image et de la question...")
        image_bytes = await image.read()

        # Traiter et sauvegarder l'image proprement
        process_image(image_bytes, image_path)

        # Sauvegarder la question reçue
        with open(question_path, "w", encoding="utf-8") as f:
            f.write(question)
        print(f"✅ Question sauvegardée sous {question_path}.")

    except Exception as e:
        print(f"❌ Exception inattendue lors de la sauvegarde: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur interne du serveur: {e}")

    return {
        "message": "Données reçues et enregistrées, voir fichiers sauvegardés.",
        "image_saved": image_path,
        "question_saved": question_path,
        "raw_image": "received_image_raw.jpg",
        "fixed_image": "fixed_image.jpg"
    }


# Lancer le serveur API
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)