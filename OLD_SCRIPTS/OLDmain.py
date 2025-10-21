import torch
import clip
import faiss
from PIL import Image
import numpy as np
import os

# Charger le modèle CLIP
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Dossier contenant les images d'œuvres d'art
data_folder = "museum_images"
images = []
image_paths = []

# Vérifier si le dossier existe
if not os.path.exists(data_folder):
    raise ValueError(f"Le dossier {data_folder} n'existe pas. Vérifiez le chemin.")

# Encoder les images et stocker les embeddings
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

# Vérifier si des images ont été chargées
if not images:
    raise ValueError("Aucune image valide trouvée dans museum_images/. Vérifiez le dossier.")

# Convertir en un tableau numpy
image_vectors = np.vstack(images)

# Création d'un index FAISS pour la recherche rapide
index = faiss.IndexFlatL2(image_vectors.shape[1])  # L2 = distance euclidienne
index.add(image_vectors)

# Définir le chemin de sauvegarde de l'index
index_path = os.path.join(os.getcwd(), "faiss_museum.index")
image_paths_path = os.path.join(os.getcwd(), "image_paths.npy")

# Sauvegarder l'index FAISS
faiss.write_index(index, index_path)
np.save(image_paths_path, np.array(image_paths))

print("Indexation terminée !")


# Fonction pour rechercher une image similaire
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


# Exemple d'utilisation
query_path = "query_image.png"  # Remplace par le chemin de l'image requête
similar_images = search_similar_image(query_path)
print("Images similaires trouvées:", similar_images)