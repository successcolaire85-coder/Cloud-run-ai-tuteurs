# app.py — UI Streamlit pour Cloud Run / Local
# -*- coding: utf-8 -*-

import os
import json
import math
import time
import random
from io import StringIO
from typing import List, Dict, Any

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import ReadTimeout, ConnectionError as ReqConnErr, HTTPError
from urllib3.util.retry import Retry
from urllib3.exceptions import ReadTimeoutError

import streamlit as st
import pandas as pd

# =========================
# Config
# =========================
API_URL_DEFAULT = "http://127.0.0.1:8080"
API_URL = os.getenv("API_URL", None) or st.secrets.get("API_URL", API_URL_DEFAULT)

st.set_page_config(
    page_title="Succès Scolaire • Détection",
    page_icon="🧠",
    layout="wide",
)

# Liste des colonnes fermées (CSV) à concaténer
Q_COLUMNS = [f"question_{i}" for i in range(24, 37)]  # 24 → 36

# Modèles et F1 (affichage sidebar & badges)
MODEL_F1: Dict[str, float] = {
    "apprentissage": 81.65,
    "autogestion": 76.35,
    "conscience-de-soie": 77.16,
    "habillete-relationnelle": 76.62,
    "perception-de-controle": 72.22,
    "rendement-scolaire": 89.86,
    "sentiment-positif": 81.70,
    "valeur": 70.70,
}

# Ordre d’affichage (optionnel)
MODEL_ORDER: List[str] = [
    "apprentissage",
    "autogestion",
    "conscience-de-soie",
    "habillete-relationnelle",
    "perception-de-controle",
    "rendement-scolaire",
    "sentiment-positif",
    "valeur",
]


# =========================
# HTTP client + Backoff helper
# =========================
@st.cache_resource
def http_client(base_url: str):
    s = requests.Session()
    retries = Retry(
        total=3, connect=3, read=3,
        backoff_factor=0.4,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        raise_on_status=False,
    )
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.base_url = base_url.rstrip("/")
    s.timeout = 60
    return s

http = http_client(API_URL)


def _post_json_with_backoff(url: str, payload: dict, session: requests.Session, *,
                            tries: int = 6, base_delay: float = 0.8, max_delay: float = 8.0):
    """
    POST JSON avec backoff exponentiel sur 503/timeout/erreurs réseau.
    Laisse remonter les autres erreurs HTTP.
    """
    delay = base_delay
    last_exc = None
    for attempt in range(1, tries + 1):
        try:
            resp = session.post(url, json=payload, timeout=session.timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"HTTP {resp.status_code}")
            else:
                resp.raise_for_status()
                return resp
        except (ReadTimeout, ReadTimeoutError, ReqConnErr) as e:
            last_exc = e
        except HTTPError as e:
            # Si vrai 4xx, inutile de retenter
            if 400 <= e.response.status_code < 500 and e.response.status_code not in (408, 425, 429):
                raise
            last_exc = e

        if attempt < tries:
            jitter = random.uniform(0, 0.2)
            time.sleep(min(max_delay, delay) + jitter)
            delay *= 1.7
    if last_exc:
        raise last_exc
    raise RuntimeError("POST backoff: échec inconnu")


# =========================
# Helpers UI / data
# =========================
def _f1_pill(model: str) -> str:
    f1 = MODEL_F1.get(model)
    if f1 is None:
        return ""
    color = "🟢" if f1 >= 80.0 else ("🟡" if f1 >= 75.0 else "🟠")
    return f"{color} F1={f1:.2f}"

def _badge(status: str) -> str:
    if status == "ok":
        return "🟢 OK"
    if status == "initializing":
        return "🟡 Initialisation"
    return "🔴 KO"

def _clean_cell(x: Any) -> str:
    s = "" if x is None else str(x)
    return s.replace("\r", " ").replace("\n", " ").replace("\t", " ").strip()

def _concat_questions(row: pd.Series, include_hours: bool = True) -> str:
    parts: List[str] = []
    for c in Q_COLUMNS:
        if c in row.index:
            val = _clean_cell(row[c])
            if val:
                parts.append(val)
    if include_hours and "hours_completed_on_creation" in row.index:
        hv = _clean_cell(row["hours_completed_on_creation"])
        if hv:
            parts.append(hv)
    txt = ". ".join(parts)
    if txt and not txt.endswith("."):
        txt += "."
    return txt


# =========================
# API calls
# =========================
def _call_health(api_url: str) -> Dict[str, Any]:
    r = http.get(f"{api_url.rstrip('/')}/health", timeout=15)
    r.raise_for_status()
    return r.json()

def _call_predict_label(api_url: str, model: str, text: str, threshold: float) -> Dict[str, Any]:
    payload = {"model": model, "text": text, "threshold": float(threshold)}
    url = f"{api_url.rstrip('/')}/predict_label"
    r = _post_json_with_backoff(url, payload, http)
    return r.json()

def _call_predict_form(api_url: str, model: str, form: Dict[str, Any], threshold: float) -> Dict[str, Any]:
    payload = {"model": model, "form": form, "threshold": float(threshold)}
    url = f"{api_url.rstrip('/')}/predict_form"
    r = _post_json_with_backoff(url, payload, http)
    return r.json()

def _call_predict_batch(api_url: str, model: str, texts: List[str], threshold: float) -> Dict[str, Any]:
    payload = {"model": model, "texts": texts, "threshold": float(threshold)}
    url = f"{api_url.rstrip('/')}/predict_batch"
    r = _post_json_with_backoff(url, payload, http)
    return r.json()

def _call_predict_multi(api_url: str, models: List[str], texts: List[str], threshold: float) -> Dict[str, Any]:
    payload = {"models": models, "texts": texts, "threshold": float(threshold)}
    url = f"{api_url.rstrip('/')}/predict_multi"
    r = _post_json_with_backoff(url, payload, http)
    return r.json()


# =========================
# Sidebar
# =========================
with st.sidebar:
    st.subheader("🔌 Source API")
    api_url = st.text_input("URL API", API_URL, help="Ex: https://api-tuteurs-xxxx-uc.a.run.app")
    st.caption("Tu peux changer l’URL dynamiquement.")

    # Santé API + modèles
    try:
        meta = _call_health(api_url)
        status = meta.get("status", "unknown")
        models_meta = meta.get("models", [])
        st.success(f"API: {_badge(status)}")
        st.caption(f"Seuil par défaut: {meta.get('default_threshold', 0.5)}")

        # Ordonner l’affichage selon MODEL_ORDER si possible
        name_to_meta = {m.get("name"): m for m in models_meta}
        ordered_names = [m for m in MODEL_ORDER if m in name_to_meta] or [m.get("name") for m in models_meta]
        if ordered_names:
            for name in ordered_names:
                m = name_to_meta[name]
                flag = "✅" if m.get("available") else ("⌛" if m.get("loading") else "❌")
                st.write(f"- {flag} **{name}** (pos_idx={m.get('pos_idx', '?')}) — {_f1_pill(name)}")
        else:
            st.warning("Aucun modèle détecté par /health.")
    except Exception as e:
        st.error(f"API: KO ({e})")
        st.stop()

    st.divider()
    st.markdown("**Choix du modèle (Onglets 1 & 2)**")
    available_model_names = [m.get("name") for m in meta.get("models", []) if m.get("available")]
    if not available_model_names:
        available_model_names = [m.get("name") for m in meta.get("models", [])]  # fallback

    # Respecter MODEL_ORDER
    ordered = [m for m in MODEL_ORDER if m in available_model_names] or available_model_names
    model_choice = st.selectbox("Modèle", ordered, index=0)
    st.caption("Pour comparer plusieurs modèles, utilise l’onglet ‘⚖️ Comparatif’.")


# =========================
# Header
# =========================
st.title("🧠 Détection — Succès Scolaire")
st.caption("UI Streamlit (Cloud Run ou local) • Essai unitaire, Batch CSV (fusion), Comparatif multi-modèles")


# =========================
# Onglets
# =========================
tab1, tab2, tab3 = st.tabs(["✨ Essai unitaire", "📂 Batch CSV (fusion Q24→Q36)", "⚖️ Comparatif multi-modèles"])


# -------------------------------------------------------------------
# Onglet 1 : Essai unitaire (Texte OU Formulaire UI)
# -------------------------------------------------------------------
with tab1:
    st.subheader("Essai unitaire")
    colA, colB = st.columns([2, 1])
    with colA:
        entry_mode = st.radio("Type d’entrée", ["Texte", "Formulaire UI"], horizontal=True)
    with colB:
        thr = st.slider("Seuil (présence)", 0.0, 1.0, float(meta.get("default_threshold", 0.5)), 0.01)

    if entry_mode == "Texte":
        txt = st.text_area(
            "Texte",
            height=160,
            placeholder="Ex: L'élève planifie seul ses tâches et respecte l'horaire."
        )
        if st.button("Prédire", type="primary", use_container_width=True):
            if not txt.strip():
                st.warning("Merci de saisir un texte.")
            else:
                try:
                    res = _call_predict_label(api_url, model_choice, txt.strip(), thr)
                    st.metric(
                        "Décision",
                        f"{'Présence' if res.get('label', 0) == 1 else 'Absence'}",
                        delta=f"p={float(res.get('prob', 0.0)):.3f} • seuil={float(res.get('threshold', thr)):.2f}"
                    )
                    with st.expander("Réponse brute"):
                        st.code(res, language="json")
                except Exception as e:
                    st.error(f"Erreur: {e}")

    else:
        # === Formulaire UI (extrait de ta spécification) ===
        st.markdown("**Évaluation (fermés)**")
        colL, colR = st.columns(2)
        with colL:
            q_attentif = st.slider("L’élève est attentif pendant les rencontres", 0, 10, 7)
            q_devoirs = st.slider("L’élève fait ses devoirs", 0, 10, 8)
            q_motive = st.slider("L’élève est motivé", 0, 10, 7)
            q_organise = st.slider("L’élève est organisé", 0, 10, 6)
        with colR:
            q_materiel = st.slider("L’élève apporte son matériel aux rencontres", 0, 10, 8)
            q_questions = st.slider("L’élève pose des questions", 0, 10, 6)
            q_horaire = st.slider("L’élève respecte l’horaire de tutorat établi", 0, 10, 7)

        st.markdown("**Fréquence des rencontres**")
        freq = st.selectbox("Fréquence par semaine",
                            ["1 fois/semaine", "2 fois/semaine", "3 fois/semaine", "4 fois/semaine", "5 fois ou plus"], index=0)

        st.markdown("**Durée moyenne des séances**")
        duree = st.selectbox("Durée", ["1h", "1h15", "1h30", "1h45", "2h", "2h30 et plus"], index=2)

        st.markdown("**Pertinence de la durée des séances (selon concentration de l’élève)**")
        pertinence = st.selectbox("Appréciation", ["Insuffisante", "Adéquate", "Trop longue"], index=1)

        st.markdown("📖 **Questions ouvertes**")
        q_duree_sugg = st.text_area(
            "Si la durée actuelle n'est pas pertinente (B ou C), quelle durée suggéreriez-vous ?",
            height=120,
            placeholder="Suggérez une durée en tenant compte de la concentration et des besoins..."
        )
        q_progres = st.text_area(
            "Quels sont les progrès de l’élève observés lors des rencontres ?",
            height=160,
            placeholder="Progrès observés (organisation, motivation, autonomie, méthodes, etc.)..."
        )
        q_points = st.text_area(
            "Quels sont les points à travailler ?",
            height=160,
            placeholder="Points à travailler (planification, attention, stratégies, etc.)..."
        )

        # Construire un dict "form" propre
        form_payload = {
            "attentif": q_attentif,
            "devoirs": q_devoirs,
            "motivation": q_motive,
            "organisation": q_organise,
            "materiel": q_materiel,
            "questions_posees": q_questions,
            "respect_horaire": q_horaire,
            "frequence": freq,
            "duree": duree,
            "pertinence_duree": pertinence,
            "duree_suggeree": q_duree_sugg.strip(),
            "progres_observes": q_progres.strip(),
            "points_a_travailler": q_points.strip(),
        }

        if st.button("Prédire (formulaire)", type="primary", use_container_width=True):
            try:
                res = _call_predict_form(api_url, model_choice, form_payload, thr)
                st.metric(
                    "Décision",
                    f"{'Présence' if res.get('label', 0) == 1 else 'Absence'}",
                    delta=f"p={float(res.get('prob', 0.0)):.3f} • seuil={float(res.get('threshold', thr)):.2f}"
                )
                with st.expander("JSON envoyé / Réponse"):
                    st.code({"sent_form": form_payload, "api_response": res}, language="json")
            except Exception as e:
                st.error(f"Erreur: {e}")


# -------------------------------------------------------------------
# Onglet 2 : Batch CSV — uniquement fusion Q24→Q36 (+ hours si présente)
# -------------------------------------------------------------------
with tab2:
    st.subheader("Batch CSV (fusion Q24→Q36 [+ hours])")
    st.caption("Le texte d’inférence est construit à partir de question_24 → question_36 (+ hours_completed_on_creation si existante).")

    thr_b = st.slider("Seuil (présence)", 0.0, 1.0, float(meta.get("default_threshold", 0.5)), 0.01, key="thr_b")
    file = st.file_uploader("Choisir un fichier CSV", type=["csv"])

    if file is not None:
        try:
            df = pd.read_csv(StringIO(file.getvalue().decode("utf-8")))
        except Exception as e:
            st.error(f"Impossible de lire le CSV: {e}")
            st.stop()

        missing = [c for c in Q_COLUMNS if c not in df.columns]
        if missing:
            st.error(f"Colonnes manquantes: {missing}")
            st.stop()

        st.write("Aperçu (max 100 lignes) :")
        df_view = df.head(100).copy()
        st.dataframe(df_view, use_container_width=True)

        # Construire corpus fusionné
        texts = []
        use_hours = ("hours_completed_on_creation" in df.columns)
        for _, row in df.iterrows():
            texts.append(_concat_questions(row, include_hours=use_hours))

        # Chunk + progress
        if st.button("Lancer les prédictions", type="primary", use_container_width=True):
            BATCH = 40
            n = len(texts)
            pages = math.ceil(n / BATCH)
            bar = st.progress(0)

            probs_all: List[float] = []
            preds_all: List[int] = []

            for i in range(pages):
                start, end = i * BATCH, min((i + 1) * BATCH, n)
                chunk = texts[start:end]
                try:
                    out = _call_predict_batch(api_url, model_choice, chunk, thr_b)
                except Exception as e:
                    st.error(f"Échec sur le lot {i+1}/{pages}: {e}")
                    st.stop()

                probs = out.get("per_model", {}).get(model_choice, {}).get("probs", [])
                preds = out.get("preds", [])
                if len(probs) != len(chunk) or len(preds) != len(chunk):
                    st.error("Réponse API inattendue (taille incohérente).")
                    st.code(out, language="json")
                    st.stop()

                probs_all.extend(probs)
                preds_all.extend(preds)

                bar.progress(int(((i + 1) / pages) * 100))
                time.sleep(0.05)

            df_out = df.copy()
            df_out["used_text"] = texts
            df_out["prob"] = probs_all[:len(df_out)]
            df_out["label"] = [1 if float(p) >= float(thr_b) else 0 for p in df_out["prob"]]

            st.success("Prédictions terminées.")
            st.dataframe(df_out.head(3000), use_container_width=True)
            st.download_button(
                "⬇️ Télécharger CSV",
                df_out.to_csv(index=False).encode("utf-8"),
                file_name="batch_fusion_q24_q36.csv",
                mime="text/csv"
            )


# -------------------------------------------------------------------
# Onglet 3 : Comparatif multi-modèles — CSV uniquement (fusion)
# -------------------------------------------------------------------
with tab3:
    st.subheader("Comparatif multi-modèles (CSV, fusion Q24→Q36)")
    st.caption("Scorage du même corpus par plusieurs modèles via `/predict_multi`, avec fallback lot-par-modèle en cas de 503/timeout.")

    # Liste des modèles disponibles (ordonnée)
    available_models = [m.get("name") for m in meta.get("models", []) if m.get("available")]
    if not available_models:
        available_models = [m.get("name") for m in meta.get("models", [])]
    ordered_models = [m for m in MODEL_ORDER if m in available_models] or available_models

    # Multiselect avec F1 en label
    def _label_with_f1(m): return f"{m}  ({_f1_pill(m)})"
    model_names = st.multiselect(
        "Sélectionne 1 à N modèles",
        ordered_models,
        default=ordered_models,  # par défaut tous
        format_func=lambda m: _label_with_f1(m)
    )

    thr_c = st.slider("Seuil (présence)", 0.0, 1.0, float(meta.get("default_threshold", 0.5)), 0.01, key="thr_c")
    file_c = st.file_uploader("CSV (comparatif)", type=["csv"], key="csv_cmp")

    if file_c is not None:
        try:
            dfc = pd.read_csv(StringIO(file_c.getvalue().decode("utf-8")))
        except Exception as e:
            st.error(f"Impossible de lire le CSV: {e}")
            st.stop()

        missing = [c for c in Q_COLUMNS if c not in dfc.columns]
        if missing:
            st.error(f"Colonnes manquantes pour concat Q24→Q36: {missing}")
            st.stop()

        st.write("Aperçu (max 100 lignes) :")
        st.dataframe(dfc.head(100), use_container_width=True)

        use_hours = ("hours_completed_on_creation" in dfc.columns)
        texts_c = [_concat_questions(row, include_hours=use_hours) for _, row in dfc.iterrows()]

        if st.button("Comparer (CSV)", type="primary", use_container_width=True):
            if not model_names:
                st.warning("Merci de sélectionner au moins un modèle.")
                st.stop()

            BATCH = 40
            n = len(texts_c)
            pages = math.ceil(n / BATCH)
            bar = st.progress(0)

            per_model_acc: Dict[str, Dict[str, list]] = {m: {"probs": [], "preds": []} for m in model_names}

            def _multi_or_fallback(chunk_texts: List[str], chosen_models: List[str]):
                try:
                    out = _call_predict_multi(api_url, chosen_models, chunk_texts, thr_c)
                    obj = out.get("per_model", {})
                    # Vérification simple de taille
                    for m in chosen_models:
                        pm = obj.get(m, {})
                        probs = pm.get("probs", [])
                        preds = pm.get("preds", [])
                        if len(probs) != len(chunk_texts) or len(preds) != len(chunk_texts):
                            raise RuntimeError("Réponse /predict_multi incohérente, fallback /predict_batch")
                    return obj
                except Exception:
                    # Fallback : un appel /predict_batch par modèle
                    agg = {}
                    for m in chosen_models:
                        out_m = _call_predict_batch(api_url, m, chunk_texts, thr_c)
                        probs = out_m.get("per_model", {}).get(m, {}).get("probs", [])
                        preds = out_m.get("preds", [])
                        if len(probs) != len(chunk_texts) or len(preds) != len(chunk_texts):
                            raise RuntimeError(f"Réponse /predict_batch incohérente pour {m}")
                        agg[m] = {"probs": probs, "preds": preds}
                    return agg

            for i in range(pages):
                start, end = i * BATCH, min((i + 1) * BATCH, n)
                chunk = texts_c[start:end]
                try:
                    obj = _multi_or_fallback(chunk, model_names)
                except Exception as e:
                    st.error(f"Échec sur le lot {i+1}/{pages}: {e}")
                    st.stop()

                for m in model_names:
                    pm = obj.get(m, {})
                    per_model_acc[m]["probs"].extend(pm.get("probs", []))
                    per_model_acc[m]["preds"].extend(pm.get("preds", []))

                bar.progress(int(((i + 1) / pages) * 100))
                time.sleep(0.05)

            # Compose un tableau comparatif final
            out = pd.DataFrame({"text_used": texts_c})
            for m in model_names:
                out[f"prob({m})"] = (per_model_acc[m]["probs"] + [None] * len(out))[:len(out)]
                out[f"label({m})"] = (per_model_acc[m]["preds"] + [None] * len(out))[:len(out)]

            st.success("Comparatif terminé.")
            st.dataframe(out.head(3000), use_container_width=True)
            st.download_button(
                "⬇️ Télécharger CSV comparatif",
                out.to_csv(index=False).encode("utf-8"),
                file_name="comparatif_multi_modeles.csv",
                mime="text/csv"
            )


# =========================
# Footer
# =========================
st.divider()
st.caption("© UI Streamlit — Succès Scolaire • API Flask sur Cloud Run / Local.")
