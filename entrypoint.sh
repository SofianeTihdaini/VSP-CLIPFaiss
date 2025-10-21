#!/bin/bash

# Lancer le serveur Ollama en arrière-plan (le '&' est crucial)
#echo "Démarrage du serveur Ollama..."
#ollama serve &

# Attendre quelques secondes pour s'assurer que le serveur est bien lancé
#sleep 5

# Lancer l'application FastAPI en avant-plan.
# 'exec' remplace le processus du script par uvicorn, ce qui est une bonne pratique.
echo "Démarrage du serveur FastAPI..."
exec uvicorn main:app --host 0.0.0.0 --port $PORT
