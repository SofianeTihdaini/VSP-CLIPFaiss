# --- Étape 1: Image de Base NVIDIA ---
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# --- Étape 2: Installation des Dépendances Système ---
RUN apt-get update && apt-get install -y \
    build-essential \
    pkg-config \
    libpoppler-cpp-dev \
    poppler-utils \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# --- Étape 3: Création de l'Environnement et Installation des Paquets Python ---
WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir --upgrade pip
RUN pip3 install --no-cache-dir -r requirements.txt

# --- Étape 4: Installation d'Ollama et du modèle ---
#RUN curl -fsSL https://ollama.com/install.sh | sh \
#    && (ollama serve &) \
#    && sleep 10 \
#    && ollama pull mistral \
#    && pkill ollama

# --- Étape 5: Copie du Code et du Script de Démarrage ---
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh
COPY . .

# --- Étape 6: Exposition du Port ---
EXPOSE 8000

# --- Étape 7: Commande de Lancement ---
CMD ["/bin/bash", "./entrypoint.sh"]
