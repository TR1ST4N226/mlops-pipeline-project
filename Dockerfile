# Étape 1 : Utilisation d'une image de base Python légère (Slim)
FROM python:3.11-slim

# Étape 2 : Définir le répertoire de travail dans le conteneur
WORKDIR /app

# Étape 3 : Copier le fichier des dépendances et les installer
# Ceci utilise le cache de Docker pour accélérer les reconstructions
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Étape 4 : Copier le reste du code (API et script d'entraînement)
COPY api.py .
COPY train.py .

# Étape 5 : Copier les fichiers du modèle et des données
# Assurez-vous que ces dossiers existent, même s'ils sont vides ou contiennent l'artefact initial
COPY models /app/models

# Étape 6 : Exposer le port par défaut de l'API FastAPI (8000)
EXPOSE 8000

# Étape 7 : Définir la commande de démarrage de l'application
# Uvicorn lance l'application 'app' dans le module 'api'
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]