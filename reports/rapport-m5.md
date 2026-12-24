# Rapport Lab 5 — Déploiement et mise à l'échelle sur KServe

## 1. Architecture de serving KServe et Knative
Le modèle `scoring-model@champion` (version 13, `lapd-crime-clearance`) a été déployé dans le namespace `scoring` via un `InferenceService` KServe en mode **Knative** (`serving/scoring-isvc-v1.yaml`). Le routage HTTP entrant est assuré par la passerelle **Kourier** exposée sur `http://localhost:30080`, qui aiguille le trafic vers le service `scoring-model-predictor` à partir de l'en-tête `Host`.

## 2. Validation fonctionnelle et cohérence du seuil
Les appels sur `/health`, `/metadata` et `/predict` via Kourier confirment le chargement de l'artefact ONNX (12,0 ko) et la stricte cohérence du seuil de décision (`0.613448`) avec le champion enregistré dans le Registry MLflow.

## 3. Autoscaling KPA et Scale-to-Zero
La configuration `serving/scoring-isvc-v1-autoscale.yaml` active l'autoscaler **KPA** (`scaleMetric: rps`, `scaleTarget: 200`, `minReplicas: 0`, `maxReplicas: 5`). En l'absence de trafic pendant 60 secondes, KServe réduit automatiquement l'instance à **0 pod** (`NoTraffic`), libérant la mémoire du cluster, puis réveille et multiplie les répliques dès l'arrivée de requêtes.

## 4. Tests de charge progressifs (100, 500 et 1000 utilisateurs)
Les essais menés avec Locust (`serving/locustfile.py`) sur les trois paliers de charge produisent les métriques suivantes :

| Run | Requêtes | RPS | P50 (ms) | P95 (ms) | P99 (ms) | Erreurs (%) |
|---|---|---|---|---|---|---|
| run_100 | 927 | 71.1 | 290 | 8700 | 9100 | 0.00 |
| run_500 | 1787 | 137.1 | 1300 | 3600 | 6000 | 0.00 |
| run_1000 | 2690 | 189.0 | 1100 | 3000 | 4700 | 0.00 |


## 5. Déploiement Canary (90 % / 10 %) et stratégie de promotion
Le manifeste `serving/scoring-isvc-canary.yaml` déploie l'image `localhost:5001/scoring-api:2.0.0` avec `canaryTrafficPercent: 10`. Le trafic entrant est réparti à **90 %** vers la révision stable (`1.0.0`) et à **10 %** vers la révision canary (`2.0.0`), tandis que l'étiquetage des révisions (`enable-tag-routing: "true"`) permet d'isoler et de valider `2.0.0` avant bascule complète à 100 %.
