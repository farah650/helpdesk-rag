# helpdesk-rag
# Fiche de cadrage — HelpdeskRAG&#32;

## Équipe

Farah Ben Said\
Amal Balti\
Aymen Reghioui\
Ahmed Hajhassen

## Cas d'usage

HelpdeskRAG est un assistant RAG qui aide un agent support IT à résoudre un incident : il retrouve les tickets déjà résolus et les sections de procédures pertinentes, puis génère en streaming une réponse sourcée que l'agent valide ou rejette.

Exemple : « A user gets error 403 on the portal after resetting their password. What should I do? » La réponse donne la cause probable, les actions proposées et ses sources (tickets et procédure).

## Problème

Les équipes support perdent du temps à chercher dans des historiques de tickets et des procédures dispersés, et un incident déjà résolu est souvent retraité de zéro. L'agent a besoin d'une réponse vérifiable, avec sa source citée, pas d'une réponse inventée.

## Cible et valeur

- **Utilisateurs** : agents support N1 et N2.
- **Clients potentiels** : DSI, centres de services, sociétés d'infogérance.
- **Gains visés** : moins de temps de recherche par ticket et moins de réaffectations.
- **perspective** :un agent qui lit les e-mails entrants, les traite et y répond automatiquement.

Le MVP ne mesure pas ces gains sur de vrais agents. Il les approche par des indicateurs de qualité : part des questions où le ticket attendu apparaît dans le top 3, et part des réponses fidèles aux sources.

## Corpus et volumétrie

| Corpus | Source | Volume |
| --- | --- | --- |
| Historique de tickets | [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (Hugging Face), CC BY-NC 4.0 | 61 765 tickets au total (anglais et allemand) ; \[N\] après filtre `language=en`, `answer` non vide et dédoublonnage ; \[N\_index\] indexés |
| Jeu de test (non indexé) | 50 tickets mis de côté avec résolution attendue | 50 questions |

Colonnes utilisées : `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `tag_1` à `tag_4`.

- Un ticket = un chunk (`subject` + `body` + `answer`), avec les colonnes ci-dessus en métadonnées filtrables.
- Le dataset ne contient aucune procédure : c'est la base de connaissances qui les apporte, d'où la comparaison de chunking sur ce corpus-là.
- Les donneés de test sont reformulées à partir des tickets mis de côté , pour mesurer le hybride par type de requête.

## Retrieval et architecture

- **Dense** (embeddings) : comprend le sens des reformulations.
- **Sparse** (BM25 ou SPLADE) : retrouve les termes et codes exacts (« 403 », « VPN »).
- **Filtres** de métadonnées sur `queue`, `type`, `priority`, tags et sur le type de source (ticket ou procédure).
- **Fusion** RRF, puis reranker cross-encoder.
- **Stockage** : Qdrant, vecteurs dense et sparse dans la même collection (à confirmer dans la doc de la version utilisée).
- **Chemin d'une requête** : React, passerelle FastAPI, embeddings dense et sparse, Qdrant, reranker, LLM (API ou vLLM), réponse streamée. PostgreSQL 16 garde l'historique et les décisions de l'agent ; Langfuse ou OTel tracent chaque étape.

## Stack

FastAPI + Pydantic v2 · Qdrant · PostgreSQL 16 (historique et DTO) · LlamaIndex (ou LangChain) · reranker cross-encoder · LLM par API (ou vLLM) · Ragas + Langfuse · Next.js (React) avec SSE · Docker Compose · GitHub Actions (ruff + pytest).

## Benchmark du chunking et de la recherche

### Chemin d'une requête dans le benchmark

Question, puis étage 1 (dense jina-v2-base-de + BM25, fusion RRF dans Qdrant, 30 candidats), puis étage 2 (reranker bge-reranker-v2-m3 sur 20 candidats), puis top 3 tickets. Les chunks sont regroupés par `ticket_id` avant de garder le top 3. Un filtre sur `queue`, `type`, `priority` est appliqué pendant la recherche.

Qdrant 1.20.2 : chaque collection contient un vecteur dense nommé `dense` (768 dimensions) et un vecteur sparse nommé `bm25`, dans la même collection. Cela confirme le point « à confirmer » de la section Retrieval.

### Effectifs

| Étape | Tickets |
|---|---|
| Dataset brut | 61 765 |
| Après nettoyage (`clean_data.py`) | 40 280 (23 769 en, 16 511 de) |
| Indexés pour le benchmark (mêmes tickets dans les 3 collections) | 5 000 |

### Les trois collections comparées

| Collection | Ce qui est indexé | Points |
|---|---|---|
| `tickets_full` | sujet + corps + réponse, ticket entier | 5 000 |
| `tickets_body` | sujet + corps, ticket entier (réponse dans le payload) | 5 000 |
| `tickets_rec512` | sujet + corps découpé en 512 caractères, chevauchement 64 (`chunking.py`) | 8 311 |

### Résultats : Hit@3 sur 50 questions

Questions : 15 identifiants, 20 paraphrases, 15 filtres (`eval/questions.jsonl`).

| Chunking | Sparse | Dense | Hybride | Hybride + reranker | Points |
|---|---|---|---|---|---|
| Ticket entier | 74 % | 80 % | 86 % | 94 % | 5 000 |
| Sujet + corps | 74 % | 84 % | 84 % | 94 % | 5 000 |
| Récursif 512/64 | 74 % | 88 % | 90 % | **96 %** | 8 311 |

MRR (même ordre de colonnes) : ticket entier 0,72 / 0,74 / 0,80 / 0,88 ; sujet + corps 0,72 / 0,75 / 0,79 / 0,88 ; récursif 0,73 / 0,81 / 0,82 / 0,87.

Hit@3 par groupe de questions, avec hybride + reranker :

| Chunking | Identifiants | Paraphrases | Filtres |
|---|---|---|---|
| Ticket entier | 100 % | 85 % | 100 % |
| Sujet + corps | 100 % | 85 % | 100 % |
| Récursif 512/64 | 100 % | 90 % | 100 % |

### Lecture des résultats

- La meilleure configuration est **hybride + reranker** pour les trois chunkings (94 à 96 %).
- Le BM25 seul échoue sur les paraphrases (mots différents) ; le dense seul échoue parfois sur les identifiants ; l'hybride les combine, le reranker remet le bon ticket en tête.
- Les trois chunkings sont **équivalents sur ces tickets** : l'écart (une question sur 50) est inférieur à la marge d'erreur (environ ±6 points).
- Les trois échecs (q20, q24, q25) sont les mêmes dans les trois collections : tickets presque identiques dans le dataset (sécurité des données médicales) et questions en anglais sur des tickets allemands.

### Décision (proposition, à confirmer par l'équipe)

Chunking **récursif 512/64** (`tickets_rec512`) avec recherche **hybride + reranker**. Raison : meilleur score, aucun inconvénient mesuré, et compatible avec les documents longs (procédures). Pour changer de choix, modifier la seule ligne `CHOSEN_STRATEGY` dans `scripts/common.py`.

### Écarts avec la fiche de cadrage ci-dessus

- Le nettoyage conserve l'anglais et l'allemand (40 280 tickets), pas seulement `language=en`. La valeur de \[N\] est donc 40 280 ; \[N\_index\] est 5 000 pour le benchmark.
- Le jeu de test n'est pas mis de côté : les 50 questions sont reformulées à partir de tickets qui restent dans l'index (option A du plan de travail), car un ticket hors index ne peut pas apparaître dans le top 3. Les tickets hors index serviront aux tests de génération (fidélité, abstention) à la séance 3.
- « Un ticket = un chunk » n'est plus la seule règle : le benchmark compare trois collections, et la proposition retient le découpage récursif 512/64 de sujet + corps, la réponse restant dans le payload.

### Limites

- 5 000 tickets sur 40 280 sont indexés ; avec l'index complet, les scores peuvent baisser.
- Les questions sont écrites à partir de tickets indexés, donc plus faciles que de vraies questions d'agents.
- Le reranker prend 10 à 30 s par question sur processeur ; les latences mesurées ne sont pas comparables entre stratégies.
- Ragas (fidélité des réponses générées) sera ajouté à la séance 3, quand le LLM sera branché.

### Reproduire

```
docker compose up -d
python scripts/download_data.py
python scripts/clean_data.py
python scripts/ingest_hybrid.py --strategy body --limit 5000 --recreate
python scripts/ingest_hybrid.py --strategy full --limit 5000 --recreate
python scripts/ingest_hybrid.py --strategy rec512 --limit 5000 --recreate
python scripts/check_questions.py
python scripts/benchmark_chunking.py
python -m pytest tests -v
python scripts/test_rag.py



```

Les résultats sont écrits dans `eval/results/` (`chunking_benchmark.csv`, `chunking_details.csv`, `chunking_benchmark.md`). Optionnel : ajouter `FASTEMBED_CACHE_PATH=<dossier>` dans `.env` pour stocker les modèles ailleurs que sur le disque système.


## Installation du LLM

Installer ollama depuis le site officiel 'https://ollama.com/download/' , puis :

```
ollama pull qwen2.5:3b
```


## Tests du moteur RAG

Configuration : `qwen2.5:3b` (Ollama), collection `tickets_rec512`, mode `hybrid` sans reranker, top 5 tickets.

```

//exemple de test:

python -c "from app.services.rag_engine import answer_question as a; r = a('System Specifications for SaaS Tool', mode='hybrid'); print(r.answer, r.abstention_reason)"

```