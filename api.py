import joblib
import os
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

# --- Configuration ---
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "model.pkl")

# 1. Charger le Modèle Globalement
# Ceci est crucial : nous chargeons le modèle une seule fois au démarrage
# de l'API pour des requêtes rapides.
try:
    model = joblib.load(MODEL_FILE)
    print("Modèle ML chargé avec succès.")
except Exception as e:
    print(f"Erreur lors du chargement du modèle: {e}")
    model = None

# 2. Initialisation de l'API
app = FastAPI(
    title="MLOps Iris Predictor API",
    description="Une API simple pour prédire la classe Iris à partir de caractéristiques.",
    version="1.0"
)

# 3. Définir le Schéma des Données d'Entrée (Pydantic)
# Ceci assure que les données reçues sont dans le format correct.
class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# 4. Point de Terminaison de Santé (Health Check)
@app.get("/health")
def check_health():
    return {"status": "ok", "model_loaded": model is not None}

# 5. Point de Terminaison de Prédiction
@app.post("/predict")
def predict_iris_class(data: IrisData):
    if model is None:
        return {"error": "Model not loaded"}, 500

    # Convertir les données Pydantic en un tableau numpy pour le modèle
    input_data = np.array([
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]).reshape(1, -1)  # reshape(1, -1) assure le format (1 ligne, 4 colonnes)

    # Faire la prédiction
    prediction = model.predict(input_data)

    # Retourner la prédiction
    return {"prediction": int(prediction[0]), "status": "success"}