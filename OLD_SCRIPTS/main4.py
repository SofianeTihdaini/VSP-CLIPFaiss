import torch
import clip
import faiss
from PIL import Image
import numpy as np
import os
import ollama
import sys

# Charger le modèle CLIP
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Dossier contenant les images d'œuvres d'art
data_folder = "museum_images"


def encode_images(folder):
    images = []
    image_paths = []

    if not os.path.exists(folder):
        raise ValueError(f"Le dossier {folder} n'existe pas. Vérifiez le chemin.")

    with torch.no_grad():
        for filename in os.listdir(folder):
            if filename.endswith(".jpg") or filename.endswith(".png"):
                img_path = os.path.join(folder, filename)
                try:
                    image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                    image_features = model.encode_image(image).cpu().numpy()
                    images.append(image_features)
                    image_paths.append(img_path)
                except Exception as e:
                    print(f"Erreur lors du traitement de {img_path}: {e}")

    if not images:
        raise ValueError("Aucune image valide trouvée dans museum_images/. Vérifiez le dossier.")

    return np.vstack(images), image_paths


# Encoder et indexer les images
image_vectors, image_paths = encode_images(data_folder)
index = faiss.IndexFlatL2(image_vectors.shape[1])
index.add(image_vectors)

# Sauvegarder l'index
index_path = "faiss_museum.index"
image_paths_path = "image_paths.npy"
faiss.write_index(index, index_path)
np.save(image_paths_path, np.array(image_paths))
print("Indexation terminée !")


# Fonction de recherche
def search_similar_image(query_image_path, top_k=1):
    if not os.path.exists(query_image_path):
        raise ValueError(f"L'image requête {query_image_path} n'existe pas.")

    query_image = preprocess(Image.open(query_image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        query_vector = model.encode_image(query_image).cpu().numpy()

    # Charger l'index FAISS et les chemins d'image
    index = faiss.read_index(index_path)
    image_paths = np.load(image_paths_path, allow_pickle=True)

    distances, indices = index.search(query_vector, top_k)
    results = [os.path.basename(image_paths[i]).rsplit('.', 1)[0] for j, i in enumerate(indices[0])]
    return results


# Fonction pour récupérer le texte correspondant
def get_description(image_name):
    description_folder = "museum_descriptions"

    for filename in os.listdir(description_folder):
        if filename.endswith(".txt") and image_name.startswith(filename.rsplit('.', 1)[0]):
            description_path = os.path.join(description_folder, filename)
            with open(description_path, "r", encoding="utf-8") as f:
                return f.read()

    print(f"Aucune description trouvée pour {image_name}.")
    return ""


# Exécuter la recherche et envoyer à Ollama
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Utilisation: python script.py <query_image_path> <question>")
        sys.exit(1)

    query_path = sys.argv[1]
    question = sys.argv[2]

    similar_images = search_similar_image(query_path)

    if not similar_images:
        print("Aucune image similaire trouvée.")
        sys.exit(1)

    image_name = similar_images[0]  # Prend la plus proche
    description_text = get_description(image_name)

    if not description_text:
        print("Impossible de continuer sans description.")
        sys.exit(1)

    # Construire le prompt pour Ollama
    instruction = "Vous êtes un guide de musée, Répondez de manière concise et rédigée avec un langage soutenu, en formulant des phrases en utilisant des virgules et des points uniquement. vos réponses doivent être précises en mettant en avant les informations les plus importantes se trouvant dans le texte avant la question."
    prompt = f"{description_text}\n\nQuestion : {question}"

    # Correction du format d'envoi à Ollama
    response = ollama.chat(
        model="llama3.2-vision",  # Assurez-vous que le modèle est bien installé et correct
        messages=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": prompt}
        ]
    )

    # Extraire uniquement le contenu de la réponse
    response_content = response.message.content if hasattr(response, 'message') and hasattr(response.message,
                                                                                            'content') else "Erreur lors de la récupération de la réponse."

    print("Réponse d'Ollama :", response_content)
