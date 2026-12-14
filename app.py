import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

def jauge_animee(pourcentage):
    """Jauge circulaire animée de 0 % jusqu'au pourcentage donné."""
    cible = round(pourcentage * 100)
    couleur = "#FF5252" if pourcentage >= 0.5 else "#00E676"
    html = f"""
    <div style="display:flex; justify-content:center; font-family:sans-serif;">
      <svg width="220" height="220" viewBox="0 0 200 200">
        <circle cx="100" cy="100" r="80" fill="none"
                stroke="rgba(255,255,255,0.12)" stroke-width="14"/>
        <circle id="arc" cx="100" cy="100" r="80" fill="none"
                stroke="{couleur}" stroke-width="14" stroke-linecap="round"
                stroke-dasharray="502.65" stroke-dashoffset="502.65"
                transform="rotate(-90 100 100)"
                style="filter: drop-shadow(0 0 6px {couleur});"/>
        <text id="nombre" x="100" y="105" text-anchor="middle"
              fill="#FFFFFF" font-size="40" font-weight="700">0%</text>
        <text x="100" y="130" text-anchor="middle"
              fill="#9FB3D1" font-size="12">probabilité de spam</text>
      </svg>
    </div>
    <script>
      const cible = {cible};
      const circonference = 502.65;
      const arc = document.getElementById("arc");
      const nombre = document.getElementById("nombre");
      const duree = 1500;
      const debut = performance.now();

      function animer(maintenant) {{
        const t = Math.min((maintenant - debut) / duree, 1);
        const fluide = 1 - Math.pow(1 - t, 3);   // ralentit vers la fin
        const valeur = cible * fluide;
        arc.style.strokeDashoffset = circonference * (1 - valeur / 100);
        nombre.textContent = Math.round(valeur) + "%";
        if (t < 1) requestAnimationFrame(animer);
      }}
      requestAnimationFrame(animer);
    </script>
    """
    components.html(html, height=240)

# --- Réglages de la page (doit être la première commande Streamlit) ---
st.set_page_config(page_title="Détecteur de phishing IA", page_icon="🤖", layout="centered")

# --- Style personnalisé (le fond bleu foncé reste celui de ton thème) ---
st.markdown("""
<style>
/* Titre avec dégradé cyan -> violet */
h1 {
    text-align: center;
    background: linear-gradient(90deg, #00E5FF, #7C4DFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}
.sous-titre {
    text-align: center; color: #9FB3D1; margin-bottom: 1.5rem;
}

/* Zone de texte */
.stTextArea textarea {
    background-color: rgba(255,255,255,0.05);
    border: 1px solid #00E5FF55;
    border-radius: 12px;
    color: #E6EEF8;
}
.stTextArea textarea:focus {
    border: 1px solid #00E5FF;
    box-shadow: 0 0 10px #00E5FF55;
}

/* Bouton avec dégradé */
.stButton > button {
    background: linear-gradient(90deg, #00B8D4, #7C4DFF);
    color: white; font-weight: 600;
    border-radius: 12px; padding: 0.6rem 2rem; border: none;
    transition: transform 0.15s, box-shadow 0.15s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px #7C4DFF66;
    color: white;
}

/* Cartes des métriques */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid #00E5FF33;
    border-radius: 14px;
    padding: 1rem;
    text-align: center;
}

/* Barre de progression */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #00E5FF, #7C4DFF);
}

/* Boîtes de verdict */
.verdict {
    border-radius: 14px; padding: 1rem 1.2rem; margin: 1rem 0;
    font-weight: 600; text-align: center; font-size: 1.1rem;
}
.verdict.danger  {background: #FF174422; border: 1px solid #FF5252; color: #FF8A80;}
.verdict.safe    {background: #00E67622; border: 1px solid #00E676; color: #69F0AE;}

/* Étiquettes des mots suspects */
.mot {
    display: inline-block; margin: 0.2rem;
    padding: 0.3rem 0.8rem; border-radius: 20px;
    background: #FF6D0033; border: 1px solid #FF9100; color: #FFD180;
}
</style>
""", unsafe_allow_html=True)

# --- Chargement du modèle ---
model = joblib.load("model.joblib")
tfidf = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]


def mots_suspects(texte, n=5):
    """Les mots du message qui poussent le plus vers 'spam'."""
    vec = tfidf.transform([texte])
    contributions = vec.multiply(classifier.coef_[0]).toarray()[0]
    noms = tfidf.get_feature_names_out()
    top = np.argsort(contributions)[::-1][:n]
    return [(noms[i], contributions[i]) for i in top if contributions[i] > 0]


# --- Barre latérale ---
with st.sidebar:
    st.header("ℹ️ À propos")
    st.write("🤖 Détecteur de phishing basé sur **TF-IDF** et une **régression logistique**.")
    st.write("🎯 Précision : environ 92 % (validation croisée).")
    st.caption("🎓 Projet pédagogique : ne remplace pas votre vigilance.")

# --- Page principale ---
st.title("🤖🛡️ Détecteur de phishing IA")
st.markdown(
    '<p class="sous-titre">📩 Colle un SMS ou un email pour savoir s\'il est suspect.</p>',
    unsafe_allow_html=True,
)

message = st.text_area("✉️ Message à analyser", height=150)

if st.button("🔍 Analyser") and message.strip():
    with st.spinner("🧠 L'IA analyse ton message..."):
        proba_spam = model.predict_proba([message])[0][list(model.classes_).index("spam")]

    #col1, col2 = st.columns(2)
    #col1.metric("📊 Probabilité de spam", f"{proba_spam:.0%}")
    #col2.metric("🧾 Verdict", "Suspect" if proba_spam >= 0.5 else "Fiable")
    #st.progress(float(proba_spam))
    jauge_animee(proba_spam)

    if proba_spam >= 0.5:
        st.markdown(
            '<div class="verdict danger">🚨 Attention : ce message ressemble à du phishing !</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="verdict safe">✅ Ce message semble fiable.</div>',
            unsafe_allow_html=True,
        )

    mots = mots_suspects(message)
    if mots:
        st.subheader("🔎 Mots qui ont déclenché l'alerte")
        etiquettes = "".join(
            f'<span class="mot">⚠️ {mot} · {poids:.2f}</span>' for mot, poids in mots
        )
        st.markdown(etiquettes, unsafe_allow_html=True)