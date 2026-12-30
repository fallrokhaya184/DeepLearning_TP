
import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import re
from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Deep Learning Studio",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"

# =====================================================
# IDENTITE VISUELLE
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --prune: #24172F;
    --ivoire: #FFF8F0;
    --corail: #E98575;
    --lilas: #B9A5D8;
    --gold: #E7C99A;
    --texte: #30283A;
    --gris: #756D7B;
}

.stApp {
    background: var(--ivoire);
    color: var(--texte);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: var(--prune);
}

[data-testid="stSidebar"] * {
    color: #FFF8F0;
}

[data-testid="stSidebar"] hr {
    border-color: #55445F;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #E5DCEB;
}

h1, h2, h3 {
    color: var(--prune);
    font-family: 'Playfair Display', serif;
}

.hero {
    background: var(--prune);
    padding: 55px 45px;
    border-radius: 25px;
    margin: 10px 0 30px 0;
    position: relative;
    overflow: hidden;
}

.hero h1 {
    color: var(--ivoire);
    font-size: 48px;
    line-height: 1.15;
    margin: 15px 0;
}

.hero p {
    color: #E6DCEB;
    font-size: 16px;
    max-width: 650px;
}

.hero-label {
    color: var(--gold);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-decoration {
    color: var(--corail);
    font-size: 95px;
    text-align: center;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 29px;
    color: var(--prune);
    font-weight: 700;
    margin: 25px 0 8px 0;
}

.subheading {
    color: var(--gris);
    font-size: 15px;
    margin-bottom: 22px;
}

.feature-card {
    background: #FFFFFF;
    border: 1px solid #EEE5E7;
    border-radius: 19px;
    padding: 24px;
    min-height: 210px;
    box-shadow: 0 5px 18px rgba(36,23,47,0.04);
}

.feature-number {
    color: var(--corail);
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 2px;
}

.feature-card h3 {
    font-size: 21px;
    margin: 15px 0 10px 0;
}

.feature-card p {
    color: var(--gris);
    font-size: 14px;
    line-height: 1.7;
}

.info-banner {
    background: #F0EAF6;
    padding: 20px;
    border-radius: 15px;
    border-left: 5px solid var(--lilas);
    color: var(--prune);
    margin: 20px 0;
}

.result-card {
    background: white;
    border: 1px solid #EEE5E7;
    border-left: 5px solid var(--corail);
    border-radius: 15px;
    padding: 23px;
    margin: 15px 0;
    color: var(--texte);
}

.result-label {
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #8B718F;
    margin-bottom: 10px;
}

.result-text {
    font-size: 18px;
    line-height: 1.7;
    color: var(--prune);
    font-weight: 600;
}

.stButton > button {
    background: var(--prune);
    color: white;
    border: 1px solid var(--prune);
    border-radius: 11px;
    min-height: 43px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: var(--corail);
    border-color: var(--corail);
    color: var(--prune);
}

[data-testid="stTextArea"] textarea {
    background: white;
    color: var(--prune);
    border: 1px solid #DCD2DE;
    border-radius: 12px;
    font-size: 15px;
}

[data-testid="stTextInput"] input {
    background: white;
    color: var(--prune);
}

.stSlider label, .stTextArea label {
    color: var(--prune) !important;
    font-weight: 700;
}

div[data-baseweb="select"] > div {
    background: white;
}

.footer {
    text-align: center;
    color: #887D8A;
    padding: 25px 0 10px 0;
    font-size: 12px;
}

hr {
    border-color: #E9DFE5;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# CHARGEMENT DES MODELES
# =====================================================

@st.cache_resource
def load_sentiment():
    model = tf.keras.models.load_model(
        MODEL_DIR / "BidirectionalLSTM.keras"
    )
    with open(MODEL_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


@st.cache_resource
def load_french():
    model = tf.keras.models.load_model(
        MODEL_DIR / "lstm_model.keras"
    )
    with open(MODEL_DIR / "tokenizer_francais.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


@st.cache_resource
def load_wolof():
    model = tf.keras.models.load_model(
        MODEL_DIR / "modele_wolof.keras"
    )
    with open(MODEL_DIR / "tokenizer_wolof.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


# =====================================================
# PRETRAITEMENT ET PREDICTION
# =====================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def generate_text(text, model, tokenizer, max_len, n_words):
    generated_text = text.strip()

    for _ in range(n_words):
        sequences = tokenizer.texts_to_sequences([generated_text])

        if not sequences or not sequences[0]:
            break

        padded = pad_sequences(
            sequences,
            maxlen=max_len,
            padding="pre"
        )

        prediction = model.predict(padded, verbose=0)[0]
        positions = np.argsort(prediction)[-10:][::-1]

        next_word = None

        for pos in positions:
            candidate = tokenizer.index_word.get(int(pos))

            if candidate and candidate != "<OOV>":
                next_word = candidate
                break

        if next_word is None:
            break

        generated_text += " " + next_word

    return generated_text


# =====================================================
# EXEMPLES INTERACTIFS
# =====================================================

def show_examples(examples, state_key):
    st.markdown("**Essayez avec un exemple :**")

    cols = st.columns(len(examples))

    for i, phrase in enumerate(examples):
        with cols[i]:
            if st.button(
                phrase,
                key=f"{state_key}_example_{i}",
                use_container_width=True
            ):
                st.session_state[state_key] = phrase
                st.rerun()


def show_result(text):
    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">RÉSULTAT DE LA GÉNÉRATION</div>
        <div class="result-text">{text}</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:25px 5px;">
        <div style="font-size:43px; color:#E98575;">✳</div>
        <h2 style="color:#FFF8F0; font-family:'Playfair Display',serif;">
            Deep Learning<br>Studio
        </h2>
        <p style="font-size:10px; letter-spacing:3px; color:#E7C99A;">
            INTELLIGENCE LAB
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("**EXPLORER**")

    page = st.radio(
        "Navigation",
        [
            "Accueil",
            "Analyse de sentiment",
            "Auto-complétion française",
            "Auto-complétion wolof"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("""
    <div style="padding:10px 0;">
        <p style="font-size:11px; color:#E7C99A; letter-spacing:2px;">
            À PROPOS
        </p>
        <p style="font-size:12px; color:#E5DCEB;">
            Une expérience interactive autour du
            traitement automatique du langage
            par Deep Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# ACCUEIL
# =====================================================

if page == "Accueil":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">BIENVENUE DANS NOTRE UNIVERS IA</div>
        <h1>L'intelligence<br>prend forme.</h1>
        <p>
            Découvrez comment les réseaux de neurones
            peuvent comprendre les sentiments et prolonger
            le langage, en français comme en wolof.
        </p>
        <div class="hero-decoration">✳</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Un laboratoire, trois expériences.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subheading">Explorez nos fonctionnalités de traitement automatique du langage.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-number">01 — COMPRENDRE</div>
            <h3>Analyse de sentiment</h3>
            <p>
                Analysez des textes en anglais pour identifier
                les sentiments positifs et les contenus
                négatifs ou problématiques.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-number">02 — COMPLÉTER</div>
            <h3>Langue française</h3>
            <p>
                Commencez une phrase et laissez le modèle
                prédire les mots susceptibles de la continuer.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-number">03 — EXPLORER</div>
            <h3>Langue wolof</h3>
            <p>
                Découvrez la génération automatique de texte
                et l'application du Deep Learning au wolof.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown("""
    <div class="info-banner">
        <b>Notre technologie</b><br>
        Les expériences reposent sur des modèles LSTM
        entraînés pour différentes tâches de traitement
        automatique du langage naturel.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# ANALYSE DE SENTIMENT
# =====================================================

elif page == "Analyse de sentiment":

    st.markdown(
        '<div class="section-heading">Analyse de sentiment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subheading">Que révèle réellement un texte ? Explorez son sentiment.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-banner">
        <b>Comment ça marche ?</b><br>
        Entrez un tweet en anglais. Le modèle analyse
        le texte et prédit sa catégorie.
    </div>
    """, unsafe_allow_html=True)

    show_examples(
        [
            "I love this product!",
            "Today is a wonderful day!",
            "This is terrible!"
        ],
        "sentiment_text"
    )

    user_text = st.text_area(
        "Votre texte",
        key="sentiment_text",
        placeholder="Write your tweet here...",
        height=130
    )

    if st.button("Analyser le sentiment", key="analyze_sentiment"):

        if not user_text.strip():
            st.warning("Veuillez saisir un texte.")

        else:
            try:
                with st.spinner("Analyse en cours..."):

                    model, tokenizer = load_sentiment()
                    cleaned = clean_text(user_text)

                    sequence = tokenizer.texts_to_sequences([cleaned])

                    padded = pad_sequences(
                        sequence,
                        maxlen=29,
                        padding="pre"
                    )

                    prediction = float(
                        model.predict(padded, verbose=0).reshape(-1)[0]
                    )

                if prediction >= 0.5:
                    st.error("Sentiment négatif / contenu problématique")
                    st.metric(
                        "Probabilité de la classe 1",
                        f"{prediction:.2%}"
                    )
                else:
                    st.success("Sentiment positif")
                    st.metric(
                        "Probabilité de la classe 0",
                        f"{1 - prediction:.2%}"
                    )

            except Exception as e:
                st.error(f"Une erreur est survenue : {e}")


# =====================================================
# AUTO-COMPLETION FRANCAISE
# =====================================================

elif page == "Auto-complétion française":

    st.markdown(
        '<div class="section-heading">Auto-complétion française</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subheading">Une phrase commence. Le modèle imagine sa suite.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-banner">
        <b>Comment ça marche ?</b><br>
        Saisissez un début de phrase. Le modèle LSTM
        prédit les mots suivants à partir du contexte.
    </div>
    """, unsafe_allow_html=True)

    show_examples(
        [
            "Le Sénégal est un pays",
            "L'intelligence artificielle permet de",
            "Les enfants jouent dans"
        ],
        "french_text"
    )

    text_fr = st.text_area(
        "Votre phrase en français",
        key="french_text",
        placeholder="Commencez à écrire ici...",
        height=130
    )

    n_words_fr = st.slider(
        "Nombre de mots à générer",
        min_value=1,
        max_value=30,
        value=10,
        key="french_slider"
    )

    if st.button("Générer la suite", key="generate_french"):

        if not text_fr.strip():
            st.warning("Veuillez saisir une phrase.")

        else:
            try:
                with st.spinner("Le modèle réfléchit..."):

                    model, tokenizer = load_french()

                    result = generate_text(
                        text_fr,
                        model,
                        tokenizer,
                        max_len=163,
                        n_words=n_words_fr
                    )

                show_result(result)

            except Exception as e:
                st.error(f"Une erreur est survenue : {e}")


# =====================================================
# AUTO-COMPLETION WOLOF
# =====================================================

elif page == "Auto-complétion wolof":

    st.markdown(
        '<div class="section-heading">Auto-complétion wolof</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subheading">Le langage wolof à la rencontre du Deep Learning.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-banner">
        <b>Comment ça marche ?</b><br>
        Entrez un début de phrase en wolof.
        Le modèle LSTM essaiera de prédire les mots suivants.
    </div>
    """, unsafe_allow_html=True)

    show_examples(
        [
            "Nit ku baax",
            "Naka nga def",
            "Jàmm rekk"
        ],
        "wolof_text"
    )

    text_wo = st.text_area(
        "Votre phrase en wolof",
        key="wolof_text",
        placeholder="Commencez à écrire ici...",
        height=130
    )

    n_words_wo = st.slider(
        "Nombre de mots à générer",
        min_value=1,
        max_value=30,
        value=10,
        key="wolof_slider"
    )

    if st.button("Générer la suite", key="generate_wolof"):

        if not text_wo.strip():
            st.warning("Veuillez saisir une phrase.")

        else:
            try:
                with st.spinner("Génération du texte en wolof..."):

                    model, tokenizer = load_wolof()

                    result = generate_text(
                        text_wo,
                        model,
                        tokenizer,
                        max_len=42,
                        n_words=n_words_wo
                    )

                show_result(result)

            except Exception as e:
                st.error(f"Une erreur est survenue : {e}")


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    DEEP LEARNING STUDIO · INTELLIGENCE ARTIFICIELLE<br>
    <span style="color:#B9A5D8;">
        Comprendre · Compléter · Explorer
    </span>
</div>
""", unsafe_allow_html=True)
