import pandas as pd

#1.charger le fichier csv

data = pd.read_csv("data.csv", sep =None, engine = "python")

#2. afficher le spremiers lignes
print("aperçu du dataset:")
print(data.head())

#3. vérifier les dimensions

print("\nDimensions du dataset :")
print(data.shape)

# 4. Vérifier les colonnes
print("\nColonnes :")
print(data.columns.tolist())

# 5. Vérifier les valeurs manquantes
print("\nValeurs manquantes :")
print(data.isnull().sum())

# 6. Supprimer les lignes incomplètes
data = data.dropna(subset=["label", "text"])

# 7. Supprimer les doublons
data = data.drop_duplicates()

# 8. Afficher la répartition des messages
print("\nRépartition des messages :")
print(data["label"].value_counts())

# 9. Vérifier les catégories
print("\nCatégories présentes :")
print(data["label"].unique())

# 10. Enregistrer le dataset nettoyé
data.to_csv("data_clean.csv", index=False)

print("\nDataset nettoyé avec succès !")
