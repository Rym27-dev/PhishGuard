
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Charger les données nettoyées
data = pd.read_csv("data_clean.csv")

X = data["text"]
y = data["label"]

# 2. Séparer les données en entraînement et test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Nombre de messages pour l'entraînement :", len(X_train))
print("Nombre de messages pour le test :", len(X_test))

# 3. Créer les deux modèles
models = {
    "Naive Bayes": MultinomialNB(fit_prior=False),
    "Regression logistique": LogisticRegression(max_iter=1000, class_weight="balanced")
}

# 4. Entraîner et évaluer les modèles
for name, model in models.items():

    print("\n------------------------------")
    print("MODELE :", name)
    print("------------------------------")

    # TF-IDF + modèle de classification
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2)
        )),
        ("classifier", model)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv)
    print("\nValidation croisée :", scores)
    print("Moyenne :", scores.mean())

    # Entraînement
    pipeline.fit(X_train, y_train)

    # Prédictions
    predictions = pipeline.predict(X_test)

    # Évaluation
    print("\nAccuracy :", accuracy_score(y_test, predictions))

    print("\nRapport de classification :")
    print(classification_report(y_test, predictions, zero_division=0))

    print("Matrice de confusion :")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["normal", "spam"]
    ))
final_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
final_model.fit(X, y)
joblib.dump(final_model, "model.joblib")
print("\nModèle sauvegardé dans model.joblib")