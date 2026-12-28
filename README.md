# Prédiction d'élucidation d'affaires criminelles (LAPD) — Fehri Jabnoun

Plateforme MLOps reproductible de bout en bout prédisant l'élucidation (`cleared`) des affaires signalées au LAPD (`lapd-crime-clearance`), avec entraînement orchestré, serving KServe, GitOps Argo CD, observabilité, audit d'équité/conformité AI Act et assistant RAG d'exploitation.

## Organisation du binôme

- **Mode** : Étudiant seul (`EXT_MIN=1 AUTEURS_MIN=1`)
- **Dépôt GitHub** : https://github.com
- **Auteur** : Fehri Jabnoun (`@fehrijabnoun771-hue`)

## Projet en ligne

- **URL publique HTTPS** : https://run.app *(image `ghcr.io/fehrijabnoun771-hue/mlops-cours-2026/scoring-api`, port 8000)*
- **Fournisseur & service** : Google Cloud Run (`GET /health`, `GET /metadata`, `POST /predict`, `GET /docs`)

## Démarrage rapide

```bash
git clone git@github.com:fehrijabnoun771-hue/mlops-cours-2026.git && cd mlops-cours-2026
cp .env.example .env && make up && make pf
uv sync && dvc repro && dvc push
uv run python -m src.train && uv run python -m src.promote
curl -fsS http://localhost:8000/health
```

## Cas d'usage

- **Problème métier** : prioriser les enquêtes LAPD (`lapd-crime-clearance`) en estimant la probabilité qu'une affaire soit élucidée (`cleared = 1`).
- **Matrice de coûts (`dataset.yaml`)** : `false_negative = 3`, `false_positive = 1`.

## Données

- **Jeu de données** : `lapd-crime-clearance` (`84 035` affaires, `13` features, classe positive `1` = `17 %`), suivi sous DVC (`s3://dvc-store/scoring`). Voir [docs/dataset-card.md](docs/dataset-card.md).

## Architecture

- **Socle (Labs 0–8)** : DVC/SeaweedFS S3 -> MLflow (`scoring-model@champion`) -> KFP -> ONNX (`model.onnx`) -> KServe -> Argo CD -> Prometheus/Grafana/Evidently -> Distroless, Fairlearn, SHAP, AI Act.
- **ADR** : [ADR-0001](docs/adr/0001-metrique-et-seuil-cout.md), [ADR-0002](docs/adr/0002-image-distroless-et-onnx.md), [ADR-0003](docs/adr/0003-extension-rag-projet.md).

## Modèle et résultats

- **Champion** : `LogisticRegression` v3 (`class_weight="balanced"`, run `10ca3f5871fa4023af8f034c55e217a8`, seuil `0.6134`).
- **Résultats test (`16 807` dossiers)** : accuracy **~78,6 %**, rappel (`TPR`) **67 %**, `FPR` **19 %**, coût métier **5 446** (`0,32`/dossier). Voir [model-card/model-card.md](model-card/model-card.md).

## Extensions

- **`ext/rag-projet` (★★★ — Fehri Jabnoun)** : assistant RAG d'exploitation (Ollama `qwen3.5:0.8b`, Qdrant `1 454` chunks, Ragas `faithfulness = 1.00`, Phoenix, guardrails). Voir [rag/RAPPORT.md](rag/RAPPORT.md).

## Équipe

- **Fehri Jabnoun** (`@fehrijabnoun771-hue`)

## Démo

- **Vidéo de démonstration (3 min)** : https://youtu.be

## Livrables

- [docs/rapport.pdf](docs/rapport.pdf) · [docs/slides.pdf](docs/slides.pdf) · [model-card/model-card.md](model-card/model-card.md) · [docs/dataset-card.md](docs/dataset-card.md)
