"""Configuration et outils partagés : ingestion hybride, recherche, benchmark.

Dense  : jina-embeddings-v2-base-de (768 dimensions, anglais + allemand)
Sparse : BM25 (anglais ou allemand selon la langue du texte)
"""
import os
import re
from functools import lru_cache

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --- Qdrant (valeurs lues dans .env, avec valeurs par défaut) ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_REST_PORT", "6333"))
QDRANT_TIMEOUT = 300  # secondes (la valeur par défaut, 5 s, est trop courte sous Docker Windows)

# --- Modèles ---
DENSE_MODEL = "jinaai/jina-embeddings-v2-base-de"
DENSE_DIM = 768
SPARSE_MODEL = "Qdrant/bm25"

# --- Noms des vecteurs dans Qdrant ---
DENSE_NAME = "dense"
SPARSE_NAME = "bm25"

# --- Une collection par stratégie de chunking ---
COLLECTIONS = {
    "full": "tickets_full",      # sujet + corps + réponse en un chunk
    "body": "tickets_body",      # sujet + corps ; réponse dans le payload
    "rec512": "tickets_rec512",  # découpage récursif 512/64 d'Ahmed (sujet + corps)
}

# --- Stratégie de chunking retenue (proposition : récursif 512/64, à confirmer par l'équipe) ---
# Pour changer de choix : remplacer "rec512" par "body" ou "full". Rien d'autre à modifier.
CHOSEN_STRATEGY = "rec512"
CHOSEN_COLLECTION = COLLECTIONS[CHOSEN_STRATEGY]

# --- Champs du payload qui servent de filtres ---
KEYWORD_FIELDS = ["queue", "type", "priority", "language", "text_lang", "source_type"]

# --- Détection simple de la langue du texte (la colonne 'language' n'est pas fiable) ---
DE_WORDS = {
    "der", "die", "das", "und", "ist", "nicht", "ich", "sie", "wir", "mit", "für",
    "von", "zu", "den", "dem", "ein", "eine", "auf", "bei", "wie", "wird", "können",
    "bitte", "haben", "sind", "sich", "auch", "es", "im", "als", "ihre", "unser",
}
EN_WORDS = {
    "the", "and", "is", "not", "i", "you", "we", "with", "for", "of", "to", "a",
    "on", "how", "will", "can", "please", "have", "are", "this", "that", "it",
    "as", "my", "our", "your", "be", "was",
}


def detect_lang(text: str) -> str:
    """Renvoie 'de' ou 'en' d'après les mots courants du texte."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in DE_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "de" if de > en else "en"


def get_client() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=QDRANT_TIMEOUT)


@lru_cache(maxsize=1)
def get_dense() -> TextEmbedding:
    return TextEmbedding(DENSE_MODEL)


@lru_cache(maxsize=2)
def get_sparse(lang: str) -> SparseTextEmbedding:
    language = "german" if lang == "de" else "english"
    return SparseTextEmbedding(SPARSE_MODEL, language=language)