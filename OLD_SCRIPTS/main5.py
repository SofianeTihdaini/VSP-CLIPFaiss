import torch
import clip
import faiss
from PIL import Image
import numpy as np
import os
import ollama
import sys
import time

# Charger le modèle CLIP
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Dossier contenant les images d'œuvres d'art
data_folder = "museum_images"

# Charger l'index FAISS et les chemins une seule fois
index_path = "faiss_museum.index"
image_paths_path = "image_paths.npy"

if os.path.exists(index_path) and os.path.exists(image_paths_path):
    index = faiss.read_index(index_path)
    image_paths = np.load(image_paths_path, allow_pickle=True)
else:
    raise ValueError("L'index FAISS ou les chemins d'image sont manquants. Exécutez d'abord l'indexation.")


# Fonction de recherche rapide avec FAISS
def search_similar_image(query_image_path, top_k=1):
    if not os.path.exists(query_image_path):
        raise ValueError(f"L'image requête {query_image_path} n'existe pas.")

    start_time = time.time()

    query_image = preprocess(Image.open(query_image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        query_vector = model.encode_image(query_image).cpu().numpy()

    distances, indices = index.search(query_vector, top_k)

    results = [os.path.basename(image_paths[i]).rsplit('.', 1)[0] for j, i in enumerate(indices[0])]

    print(f"🔍 Recherche FAISS en {time.time() - start_time:.3f} secondes")
    return results


# Fonction pour récupérer la description d'un fichier texte partiel
def get_description(image_name):
    description_folder = "museum_descriptions"

    for filename in os.listdir(description_folder):
        if filename.endswith(".txt") and filename.rsplit('.', 1)[0] in image_name:
            description_path = os.path.join(description_folder, filename)
            with open(description_path, "r", encoding="utf-8") as f:
                return f.read()

    print(f"⚠️ Aucune description trouvée pour {image_name}.")
    return ""


# Exécuter la recherche et envoyer à Ollama
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Utilisation: python script.py <query_image_path> <question>")
        sys.exit(1)

    query_path = sys.argv[1]
    question = sys.argv[2]

    start_time_total = time.time()

    similar_images = search_similar_image(query_path)

    if not similar_images:
        print("❌ Aucune image similaire trouvée.")
        sys.exit(1)

    image_name = similar_images[0]  # Prend la plus proche
    description_text = get_description(image_name)

    if not description_text:
        print("❌ Impossible de continuer sans description.")
        sys.exit(1)

    # Construire le prompt pour Ollama
    instruction = "Vous êtes un guide de musée, Répondez de manière concise et rédigée avec un langage soutenu, en formulant des phrases en utilisant des virgules et des points uniquement. vos réponses doivent être précises en mettant en avant les informations les plus importantes se trouvant dans le texte avant la question."
    prompt = f"{description_text}\n\nQuestion : {question}"

    # Envoi du prompt à Ollama avec optimisation
    ollama_start = time.time()
    response = ollama.chat(
        model="mistral",  # Tester un modèle plus léger
        messages=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt}
        ]
    )
    response_time = time.time() - ollama_start

    # Extraire uniquement le contenu de la réponse
    response_content = response.message.content if hasattr(response, 'message') and hasattr(response.message,
                                                                                            'content') else "Erreur lors de la récupération de la réponse."

    print(f"🤖 Réponse d'Ollama en {response_time:.3f} secondes :\n{response_content}")
    print(f"⏳ Temps total d'exécution : {time.time() - start_time_total:.3f} secondes")
