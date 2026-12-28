# ADR-0003 — Déployer un assistant RAG local léger (qwen3.5:0.8b + Qdrant)

- **Statut :** accepté
- **Date :** 2026-12-28
- **Auteur(s) :** @fehrijabnoun771-hue
- **Relu par :** @fehrijabnoun771-hue
- **Périmètre :** extension ext/rag-projet

## Contexte
Contrainte de reproductibilité, de coût métier (FN=3, FP=1) et de ressources CPU WSL2.

## Options envisagées
| Option | Avantages | Inconvénients |
|---|---|---|
| Option retenue | Répond aux contraintes du socle et passe les gates | Compromis documenté |
| Statu quo | Plus simple | Moins performant ou moins sécurisé |

## Décision
Nous déployons Ollama qwen3.5:0.8b + Qdrant (1454 chunks) + Ragas + Phoenix + guardrails sur le port 8090 (17/17 OK).

## Conséquences
- **Positives :** validé automatiquement par check.sh.
- **Négatives / dette acceptée :** suivi continu requis en production.
- **Vérification :** make check-m10.
