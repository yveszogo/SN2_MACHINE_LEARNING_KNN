import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


# Hyperparametres

dataset = "Loan_Approval_Prediction.csv"

k_underfit = 101
k_overfit = 1 
taille_test = 0.2
random_state = 42
appliquer_smote = True

grille_k = list(range(1, 31))

colonne_mode = ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]
colonne_mediane = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
colonne_capp = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
zones_poss = ["Rural", "Semiurban", "Urban"]
valeurs_duree_pret = [360, 180, 480, 300, 240, 120, 84, 60, 36, 12]


# Chargement
@st.cache_data
def charger_donnees():
    """Charge le dataset, supprime la colonne Loan_ID, convertit Dependents en numerique,"""
    df = pd.read_csv(dataset)
    df = df.drop(columns=["Loan_ID"])
    df["Dependents"] = pd.to_numeric(df["Dependents"].replace("3+", "3"))
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    df["Married"] = df["Married"].map({"Yes": 1, "No": 0})
    df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0})
    df["Self_Employed"] = df["Self_Employed"].map({"Yes": 1, "No": 0})
    df = pd.get_dummies(df, columns=["Property_Area"], dtype=int)
    return df

# Pretraitement
@st.cache_resource
def preparer_donnees():
    df = charger_donnees()
    X = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=taille_test, random_state=random_state, stratify=y
    )

    valeurs_mode = {}
    for col in colonne_mode:
        valeur = X_train[col].mode()[0]
        X_train[col] = X_train[col].fillna(valeur)
        X_test[col] = X_test[col].fillna(valeur)
        valeurs_mode[col] = valeur

    valeurs_mediane = {}
    for col in colonne_mediane:
        valeur = X_train[col].median()
        X_train[col] = X_train[col].fillna(valeur)
        X_test[col] = X_test[col].fillna(valeur)
        valeurs_mediane[col] = valeur

    bornes_outliers = {}
    for col in colonne_capp:
        q1, q3 = X_train[col].quantile(0.25), X_train[col].quantile(0.75)
        iqr = q3 - q1
        basse, haute = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bornes_outliers[col] = (basse, haute)
        X_train[col] = X_train[col].clip(basse, haute)
        X_test[col] = X_test[col].clip(basse, haute)

    stats_standardisation = {}
    for col in colonne_mediane:
        moyenne, ecart_type = X_train[col].mean(), X_train[col].std()
        X_train[col] = (X_train[col] - moyenne) / ecart_type
        X_test[col] = (X_test[col] - moyenne) / ecart_type
        stats_standardisation[col] = (moyenne, ecart_type)

    stats = {
        "mode": valeurs_mode,
        "mediane": valeurs_mediane,
        "bornes_outliers": bornes_outliers,
        "standardisation": stats_standardisation,
        "colonnes_finales": list(X_train.columns),
    }
    return X_train, X_test, y_train, y_test, stats


def transformer_observation(observation: dict, stats: dict) -> pd.DataFrame:
    """Applique a une nouvelle observation exactement les memes
    calculs que sur le train : encodage, imputation, capping, standardisation."""
    obs = dict(observation)

    obs["Gender"] = {"Male": 1, "Female": 0}[obs["Gender"]]
    obs["Married"] = {"Yes": 1, "No": 0}[obs["Married"]]
    obs["Education"] = {"Graduate": 1, "Not Graduate": 0}[obs["Education"]]
    obs["Self_Employed"] = {"Yes": 1, "No": 0}[obs["Self_Employed"]]

    for col, valeur in stats["mode"].items():
        if obs.get(col) is None:
            obs[col] = valeur
    for col, valeur in stats["mediane"].items():
        if obs.get(col) is None:
            obs[col] = valeur

    for col, (basse, haute) in stats["bornes_outliers"].items():
        obs[col] = min(max(obs[col], basse), haute)

    for col, (moyenne, ecart_type) in stats["standardisation"].items():
        obs[col] = (obs[col] - moyenne) / ecart_type

    zone = obs.pop("Property_Area")
    for z in zones_poss:
        obs[f"Property_Area_{z}"] = 1 if zone == z else 0

    df_obs = pd.DataFrame([obs])
    df_obs = df_obs.reindex(columns=stats["colonnes_finales"], fill_value=0)
    return df_obs


# Entrainement (sous-apprentissage | sur-apprentissage | optimal)
@st.cache_resource
def entrainer_modeles():
    """3 modeles sur les memes donnees : K trop grand, K=1, et un modele trouve par
    GridSearchCV (K + metrique + ponderation, validation croisee à 5 plis). SMOTE est mis
    dans le pipeline de recherche pour etre recalcule a chaque plis et eviter la fuite
    de donnees pendant la validation croisee."""
    X_train, X_test, y_train, y_test, _ = preparer_donnees()

    if appliquer_smote:
        X_train_eq, y_train_eq = SMOTE(random_state=random_state).fit_resample(X_train, y_train)
    else:
        X_train_eq, y_train_eq = X_train, y_train

    modele_underfit = KNeighborsClassifier(n_neighbors=k_underfit).fit(X_train_eq, y_train_eq)
    modele_overfit = KNeighborsClassifier(n_neighbors=k_overfit).fit(X_train_eq, y_train_eq)

    pipeline = ImbPipeline([("smote", SMOTE(random_state=random_state)), ("knn", KNeighborsClassifier())])
    grille = {
        "knn__n_neighbors": grille_k,
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan", "minkowski"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    recherche = GridSearchCV(pipeline, grille, cv=cv, scoring="f1", n_jobs=-1)
    recherche.fit(X_train, y_train)
    modele_optimal = recherche.best_estimator_

    p = recherche.best_params_
    nom_optimal = f"Optimal (K={p['knn__n_neighbors']}, {p['knn__metric']}, poids={p['knn__weights']})"

    modeles = {
        f"Sous-apprentissage (K={k_underfit})": modele_underfit,
        f"Sur-apprentissage (K={k_overfit})": modele_overfit,
        nom_optimal: modele_optimal,
    }

    lignes = []
    for nom, mdl in modeles.items():
        pred = mdl.predict(X_test)
        proba = mdl.predict_proba(X_test)[:, 1]
        lignes.append({
            "Modele": nom,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
        })
    tableau = pd.DataFrame(lignes).set_index("Modele")

    return modeles, tableau, nom_optimal, recherche.best_params_


def predire(modele, observation_transformee):
    classe = modele.predict(observation_transformee)[0]
    proba = modele.predict_proba(observation_transformee)[0, 1]
    return classe, proba


# Interface
def lancer_interface():
    st.set_page_config(page_title="Prédiction Statut de Prêt avec KNN", page_icon="", layout="wide")

    st.title("Prédiction du statut de prêt avec KNN")
    st.caption("Projet Machine Learning  : Yves ZOGO (Dataset Loan+Approval+Prediction)")

    with st.spinner("Préparation des données et entraînement des modèles"):
        X_train, X_test, y_train, y_test, stats = preparer_donnees()
        modeles, tableau, nom_optimal, meilleurs_parametres = entrainer_modeles()

    modele_optimal = modeles[nom_optimal]

    with st.sidebar:
        st.header("À propos")
        st.markdown(
            "3 modèles KNN, avec le meme pipeline de prétraitement :\n\n"
            f"- Sous-apprentissage (K={k_underfit})\n"
            f"- Sur-apprentissage (K={k_overfit})\n"
        )
        st.markdown("**Meilleurs paramètres trouvés :**")
        st.json(meilleurs_parametres)

    onglet_prediction, onglet_metriques = st.tabs(["Prédiction", "Métriques et comparaison"])

    with onglet_prediction:
        st.subheader("Renseignez le dossier du prêt")
        col1, col2, col3 = st.columns(3)
        with col1:
            genre = st.selectbox("Genre", ["Male", "Female"])
            marie = st.selectbox("Marié(e)", ["Yes", "No"])
            dependents = st.selectbox("Personnes à charge", [0, 1, 2, 3])
            education = st.selectbox("Niveau d'éducation", ["Graduate", "Not Graduate"])
        with col2:
            independant = st.selectbox("Travailleur indépendant", ["No", "Yes"])
            credit_ok = st.selectbox("Historique de crédit favorable", ["Oui", "Non"])
            zone = st.selectbox("Zone du bien", zones_poss)
            duree_pret = st.selectbox("Durée du prêt en mois", valeurs_duree_pret)
        with col3:
            revenu = st.number_input("Revenu du demandeur", min_value=0, value=5000, step=100)
            revenu_co = st.number_input("Revenu du co-demandeur", min_value=0, value=0, step=100)
            montant = st.number_input("Montant du prêt en milliers", min_value=0, value=120, step=5)

        if st.button("Prédire", type="primary"):
            observation = {
                "Gender": genre, "Married": marie, "Dependents": dependents, "Education": education,
                "Self_Employed": independant, "ApplicantIncome": revenu, "CoapplicantIncome": revenu_co,
                "LoanAmount": montant, "Loan_Amount_Term": duree_pret,
                "Credit_History": 1.0 if credit_ok == "Oui" else 0.0, "Property_Area": zone,
            }
            obs_transformee = transformer_observation(observation, stats)
            classe, proba = predire(modele_optimal, obs_transformee)

            if classe == 1:
                st.success(f"Probabilité favorable à: **{proba:.1%}**")
            else:
                st.error(f"Probabilité de refus à : **{proba:.1%}**")
            st.caption(f"Modèle utilisé : {nom_optimal}")

    with onglet_metriques:
        st.subheader("Comparaison des 3 modèles")
        st.dataframe(tableau.style.format("{:.3f}").highlight_max(axis=0, color="blue"))

        fig, ax = plt.subplots(figsize=(10, 5))
        tableau.plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1.05)
        plt.xticks(rotation=10, ha="right")
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Matrices de confusion")
        colonnes_cm = st.columns(len(modeles))
        for colonne, (nom, mdl) in zip(colonnes_cm, modeles.items()):
            with colonne:
                pred = mdl.predict(X_test)
                fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
                ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["Refusé", "Approuvé"]).plot(
                    ax=ax_cm, cmap="Blues", colorbar=False
                )
                ax_cm.set_title(nom, fontsize=8)
                st.pyplot(fig_cm)

    st.divider()


if __name__ == "__main__":
    lancer_interface()
