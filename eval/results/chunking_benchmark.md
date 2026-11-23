### Hit@3 (MRR) par stratégie et par configuration, toutes questions

| Stratégie | Sparse seul | Dense seul | Hybride | Hybride + reranker |
|---|---|---|---|---|
| A. Ticket entier (sujet+corps+réponse) | 74 % (0.72) | 80 % (0.74) | 86 % (0.80) | 94 % (0.88) |
| B. Problème seul (sujet+corps) | 74 % (0.72) | 84 % (0.75) | 84 % (0.79) | 94 % (0.88) |
| C. Récursif 512/64 (Ahmed) | 74 % (0.73) | 88 % (0.81) | 90 % (0.82) | 96 % (0.87) |

### Tableau du plan : configuration « Hybride + reranker »

| Stratégie | Hit@3 | MRR | Points Qdrant | Latence (ms) |
|---|---|---|---|---|
| A. Ticket entier (sujet+corps+réponse) | 94 % | 0.88 | 5000 | 32240 |
| B. Problème seul (sujet+corps) | 94 % | 0.88 | 5000 | 16888 |
| C. Récursif 512/64 (Ahmed) | 96 % | 0.87 | 8311 | 10990 |

### Hit@3 par groupe de questions : configuration « Hybride + reranker »

| Stratégie | Identifiants | Paraphrases | Filtres |
|---|---|---|---|
| A. Ticket entier (sujet+corps+réponse) | 100 % (15 q.) | 85 % (20 q.) | 100 % (15 q.) |
| B. Problème seul (sujet+corps) | 100 % (15 q.) | 85 % (20 q.) | 100 % (15 q.) |
| C. Récursif 512/64 (Ahmed) | 100 % (15 q.) | 90 % (20 q.) | 100 % (15 q.) |