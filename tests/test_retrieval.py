"""Tests automatiques de la recherche (nécessite Qdrant lancé et la collection retenue)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pytest

from common import CHOSEN_COLLECTION as COLLECTION
from retrieval import search, top_tickets

QUESTION = "unauthorized access to medical records"


@pytest.mark.parametrize("mode", ["sparse", "dense", "hybrid"])
def test_filtre_queue(mode):
    """Une requête filtrée par queue ne renvoie que des tickets de cette file."""
    hits = search(QUESTION, mode, COLLECTION, k=20, queue="IT Support")
    assert len(hits) > 0
    assert all(h["queue"] == "IT Support" for h in hits)


def test_filtre_priority():
    """Une requête filtrée par priorité ne renvoie que cette priorité."""
    hits = search(QUESTION, "hybrid", COLLECTION, k=20, priority="high")
    assert len(hits) > 0
    assert all(h["priority"] == "high" for h in hits)


def test_resultats_ont_un_score():
    hits = search(QUESTION, "hybrid", COLLECTION, k=5)
    assert len(hits) == 5
    assert all("score" in h and "ticket_id" in h for h in hits)


def test_top_tickets_regroupe_les_chunks():
    """Deux chunks du même ticket comptent pour un seul ticket."""
    hits = [{"ticket_id": 7}, {"ticket_id": 7}, {"ticket_id": 3}, {"ticket_id": 9}, {"ticket_id": 5}]
    assert top_tickets(hits, 3) == [7, 3, 9]