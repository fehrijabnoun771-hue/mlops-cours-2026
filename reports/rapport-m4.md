# Rapport Lab 4 — Packaging du modèle de scoring en image Docker

## 1. Export ONNX et équivalence numérique
Le modèle `scoring-model@champion` (version 13, entraîné sur le dataset `lapd-crime-clearance`) a été exporté vers `packaging/model/model.onnx` (12,0 ko) en conservant le typage natif de chaque variable (`DoubleTensorType` pour les variables numériques, `Int64TensorType` pour les catégories entières telles que `AREA`, `Rpt Dist No`, `Part 1-2`, `Crm Cd`, `Premis Cd`, et `StringTensorType` pour `Vict Sex` et `Vict Descent`). La validation sur les 16 807 lignes du jeu de test confirme un écart maximal de probabilité de `1,29e-07` et **100,0 %** de décisions identiques au seuil optimal (`0,613448`).

## 2. Conception de l'API FastAPI et validation des entrées
Le service `packaging/app/serve.py` expose les endpoints `/health`, `/metadata`, `/predict` et `/metrics` (Prometheus). Les schémas Pydantic stricts rejettent immédiatement (HTTP 422) toute requête incomplète ou mal typée avant l'exécution du graphe ONNX, et l'instrumentation Prometheus suit le volume de requêtes par code retour, la latence d'inférence (`Histogram`) et la distribution des scores prédits.

## 3. Optimisation multi-stage et durcissement Docker
Comparaison entre l'image monolithique de référence (`scoring-api:naive`, 2,49 Go) et l'image de production multi-stage (`localhost:5001/scoring-api:1.0.0`, basée sur `python:3.12-slim`) :
- Réduction massive de l'empreinte disque en ne conservant dans le stage final que `onnxruntime`, `fastapi`, `uvicorn` et `prometheus-client` (sans `scikit-learn`, `pandas`, compilateurs ni caches `pip`).
- Durcissement sécurité : exécution sous l'utilisateur non-privilégié `ml` (`UID 10001`), système de fichiers racine en lecture seule (`--read-only --tmpfs /tmp`), suppression des capabilities Linux (`--cap-drop ALL`) et sonde `HEALTHCHECK` native sur `/health`.

## 4. Benchmark de latence (scikit-learn vs ONNX Runtime vs HTTP)
Les mesures réalisées sur 300 requêtes (`packaging/app/benchmark.py`) montrent un gain de latence considérable :
- `sklearn_pipeline` (1 ligne) : P50 = **13,385 ms**, P95 = **21,747 ms**, P99 = **27,302 ms**
- `onnx_python` (1 ligne) : P50 = **0,106 ms**, P95 = **0,321 ms**, P99 = **0,420 ms** (accélération **×126,1** sur P50)
- `onnx_batch_100` (100 lignes) : P50 = **0,558 ms**, P95 = **0,959 ms**, P99 = **2,384 ms**

## 5. Audit de sécurité (Trivy & ModelScan) et comparaison BentoML
- **Trivy (`reports/trivy_naive.txt` vs `reports/trivy_optimized.txt`)** : l'élimination des paquets système et dépendances Python superflues réduit fortement la surface d'attaque et le nombre de CVE `HIGH`/`CRITICAL`.
- **ModelScan (`reports/modelscan_onnx.txt` vs `reports/modelscan_pickle.txt`)** : l'artefact `model.onnx` est certifié sain (`No issues found`), tandis que le modèle sérialisé au format Pickle (`packaging/scan-demo/`) est immédiatement signalé en sévérité `CRITICAL` pour exécution de code arbitraire au chargement.
- **BentoML (`scoring-api:bentoml`)** : offre un packaging déclaratif rapide (`bentofile.yaml`) mais embarque par défaut le runtime `scikit-learn` complet au format Pickle, ce qui augmente la taille d'image, la latence d'inférence et l'exposition aux risques de désérialisation par rapport à l'architecture FastAPI + ONNX retenue pour la production.
