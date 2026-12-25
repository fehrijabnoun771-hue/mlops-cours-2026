# Rapport Lab 6 — Chaîne CI/CD/CT de bout en bout sur Kubernetes

## 1. Intégration Continue (CI) et contrôle qualité
Le workflow GitHub Actions (`.github/workflows/ci.yml`) exécute automatiquement à chaque `push` et `pull_request` le contrôle statique et le formatage (`ruff check` et `ruff format --check`), la suite de **37 tests unitaires** (`pytest` couvrant le contrat de données, l'API FastAPI/ONNX, le déclencheur CT et les overlays Kustomize), puis la construction multi-stage de l'image Docker, l'audit de sécurité (`Trivy` et `ModelScan`) et la publication sur **GitHub Container Registry (`ghcr.io`)**.

## 2. Déploiement Continu (CD) GitOps avec Kustomize et Argo CD
Les manifests Kubernetes sont structurés avec **Kustomize** (`k8s/base`, `k8s/overlays/staging`, `k8s/overlays/prod`) et pilotés par **Argo CD** (`k8s/argocd-app.yaml`, synchronisation automatique + `selfHeal`). Les environnements `scoring-staging` et `scoring-prod` reflètent en permanence l'état déclaratif versionné dans `main`.

## 3. Ré-entraînement Continu (CT) déclenché par dérive
Le service `pipelines/trigger_ct.py` surveille la dérive statistique des données entrantes avec **Evidently** (`trigger_ct detect`). Dès que la part de variables dérivées dépasse le seuil configuré (15,38 % détectés sur `TIME OCC` et `Vict Age`), le webhook `/drift` authentifié (`CT_WEBHOOK_TOKEN`) soumet automatiquement le pipeline **Kubeflow Pipelines** (`ct-pipeline` / `scoring-ct`), qui ré-entraîne, évalue et compare le candidat au `@champion` actuel dans MLflow.

## 4. Promotion Canary en production et traçabilité GitOps
Le module `pipelines/gitops.py` pilote la mise en production par commits Git traçables : déploiement progressif en mode Canary à **10 %** (`gitops deploy --env prod --canary 10 --push`), validation de la révision candidate, puis promotion à **100 %** (`gitops promote --push`) synchronisée par Argo CD.

## 5. Bilan de bout en bout et pistes d'amélioration
La boucle complète **Code / Données → CI (tests + sécurité) → Registry → Argo CD (staging) → CT (dérive Evidently + KFP) → Canary & Promotion (prod)** est opérationnelle et reproductible. En perspective, l'ajout d'une analyse automatique des métriques Prometheus (latence P95 et taux d'erreur 5xx) permettrait d'automatiser la décision `promote` vs `rollback`.
