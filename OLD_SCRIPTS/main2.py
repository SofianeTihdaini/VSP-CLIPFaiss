import torch
import clip
import faiss
import requests
import argparse
from PIL import Image
import numpy as np
import os
import uuid

# Charger le modèle CLIP
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Définition des chemins
index_path = os.path.join(os.getcwd(), "faiss_museum.index")
image_paths_path = os.path.join(os.getcwd(), "image_paths.npy")


def search_similar_image(query_image_path, top_k=1):
    if not os.path.exists(query_image_path):
        raise ValueError(f"L'image requête {query_image_path} n'existe pas.")

    query_image = preprocess(Image.open(query_image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        query_vector = model.encode_image(query_image).cpu().numpy()

    # Charger l'index FAISS et les chemins d'image
    index = faiss.read_index(index_path)
    image_paths = np.load(image_paths_path, allow_pickle=True)

    # Recherche de l'image la plus similaire
    distances, indices = index.search(query_vector, top_k)

    results = [(image_paths[i], distances[0][j]) for j, i in enumerate(indices[0])]
    return results


def send_to_llm(session_id, image_name, question):
    llm_url = "http://127.0.0.1:5050/chat"
    payload = {"send_query": "true", "query": f"{image_name}: {question}", "session_id": session_id}
    response = requests.post(llm_url, data=payload)
    return response.json() if response.status_code == 200 else {"error": "LLM request failed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query_image", help="Chemin de l'image requête")
    parser.add_argument("question", help="Question à poser au LLM")
    parser.add_argument("--session_id", help="ID de session pour le LLM", default=str(uuid.uuid4()))
    args = parser.parse_args()

    similar_images = search_similar_image(args.query_image)
    if similar_images:
        best_match = os.path.basename(similar_images[0][0])  # Récupère le nom du fichier
        image_name = os.path.splitext(best_match)[0]  # Enlève l'extension
        llm_response = send_to_llm(args.session_id, image_name, args.question)
        print("Réponse du LLM:", llm_response)
