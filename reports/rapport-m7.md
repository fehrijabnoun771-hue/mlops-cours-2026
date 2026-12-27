# Rapport Lab 7 — Monitoring & observabilité ML en production

## 1. Instrumentation de l'API et métriques Prometheus
L'API de scoring (`packaging/app/serve.py`) expose désormais `/metrics` via `prometheus-client` avec des métriques techniques (`http_requests_total`, `ml_inference_latency_seconds`) et métier (`ml_predictions_total`, `ml_prediction_score`, `ml_predictions_by_group_total`, `ml_model_info`), ainsi qu'un journal structuré en JSON sur la sortie standard.

## 2. Stack d'observabilité et tableau de bord Grafana
La stack complète (`kube-prometheus-stack`, `prometheus-pushgateway`, `loki` et `alloy`) est déployée dans le namespace `monitoring`. Un `PodMonitor` (`scoring-api`) collecte automatiquement les métriques des révisions KServe et alimente le dashboard Grafana `scoring-overview`.

## 3. Détection de dérive statistique (Evidently + Pushgateway + Loki)
Le CronJob `scoring-drift` (`monitoring/evidently-job/calc_drift.py`) lit les prédictions récentes dans Loki sur une fenêtre glissante de 60 minutes, les compare à la référence DVC versionnée (`data/processed/train.csv`) via le score PSI d'Evidently, pousse les séries `ml_drift_score` dans Prometheus via Pushgateway et archive le rapport HTML sur S3 (`s3://monitoring/drift-reports`).

## 4. Alertes SLO, runbooks et routage Alertmanager
Les règles `PrometheusRule` (`scoring.alerts`) surveillent le taux d'erreur 5xx (`ScoringHighErrorRate`), la latence P95 (`ScoringHighLatencyP95`), la dérive PSI (`ScoringFeatureDriftDetected`) et la disponibilité de la cible (`ScoringTargetDown`), chacune liée à son runbook (`monitoring/runbooks.md`) et routée par `AlertmanagerConfig` (`scoring-slack`).

## 5. Analyse métrique du canary et boucle fermée CT
Le script `monitoring/canary_analysis.py` compare objectivement les révisions `stable` et `canary` sur les critères de trafic, erreurs, latence P95 et taux de décisions avant toute promotion GitOps (`reports/m7/canary-analysis.md`). Couplé au webhook CT du Lab 6, ce dispositif ferme la boucle d'observabilité et de ré-entraînement continu en production.
