import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
import joblib
import os

# --- Configuration du projet ---
# Nous allons simuler le chemin où nous stockons le modèle
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "model.pkl")

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def train_model():
    """
    Charge les données, entraîne un modèle de régression logistique
    et le sauvegarde.
    """
    print("--- Démarrage de l'entraînement ---")

    # 1. Chargement des données (Utilisation de l'exemple Iris)
    # Dans un vrai projet MLOps, ces données viendraient du dossier 'data'.
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target

    print(f"Forme des données (X): {X.shape}")

    # 2. Séparation des données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Entraînement du Modèle
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    print("Modèle entraîné avec succès.")

    # 4. Évaluation du Modèle (Simple pour l'instant)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Précision (Accuracy) sur le jeu de test : {accuracy:.4f}")

    # 5. Sauvegarde du Modèle
    # joblib est recommandé pour les modèles scikit-learn
    joblib.dump(model, MODEL_FILE)
    print(f"Modèle sauvegardé à : {MODEL_FILE}")

    # 6. Sauvegarde des métriques (future utilisation MLOps)
    # Ceci est un placeholder pour la métrique que nous utiliserons plus tard
    with open("metrics.txt", "w") as f:
        f.write(f"accuracy: {accuracy}\n")

    print("--- Fin de l'entraînement ---")
    return accuracy

if __name__ == "__main__":
    train_model()