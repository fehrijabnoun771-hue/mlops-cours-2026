# Model Card — scoring-model

## 1. Détails du modèle

- **Nom et version** : `scoring-model` v3 (alias `@champion`)
- **Type de modèle** : Pipeline scikit-learn (`LogisticRegression`) exporté en ONNX (`packaging/model/model.onnx`)
- **Seuil de décision** : `0.6134` (minimisation du coût métier asymétrique)
- **Artefacts et traçabilité** : MLflow Registry (`fff56ae4e9a043caa8a5ec9112339824`), données DVC, déploiement GitOps Argo CD

## 2. Usage prévu

- **Usage primaire** : Aide à la décision et priorisation opérationnelle sur les dossiers du jeu de données `dataset.yaml` (classe positive `1` = alerte / refus).
- **Utilisateurs visés** : Analystes métier et équipes d'évaluation supervisées par un opérateur humain.
- **Usages interdits** : Décision automatisée sans intervention humaine, refus automatique sans recours, ciblage discriminatoire selon `Vict Age`, `Vict Sex` ou `Vict Descent`, réutilisation hors périmètre géographique ou temporel.

## 3. Facteurs

- **Attributs sensibles audités (`dataset.yaml`)** : `Vict Age` (tranches `<25`, `>=25`), `Vict Sex`, `Vict Descent`.
- **Proxies identifiés** : Des variables corrélées (`AREA`, `Premis Cd`, `Crm Cd`, `weapon_present`) permettent de reconstituer partiellement les groupes sensibles même après suppression de la colonne.
- **Facteurs d'environnement** : Distribution temporelle et géographique des dossiers (`TIME OCC`, `LAT`, `LON`, `report_delay_days`).

## 4. Métriques

- **Performance globale au seuil `0.6134`** : taux de refus `26.8%`, coût métier total `5446` sur `16807` dossiers de test.

### Attribut sensible : `Vict Age`

- **Demographic Parity Diff** : `0.296` | **Ratio acceptation (4/5)** : `0.675` | **Equalized Odds Diff** : `0.457`

| Groupe | n | Défaut réel | Refus [IC 95 %] | TPR | FPR | Coût/demande |
|---|---|---|---|---|---|---|
| <25 | 1856 | 22% | 39% [36% ; 41%] | 76% | 28% | 0.37 |
| >=25 | 10848 | 19% | 31% [31% ; 32%] | 72% | 22% | 0.34 |
| nan | 4103 | 10% | 9% [8% ; 10%] | 31% | 7% | 0.27 |
### Attribut sensible : `Vict Sex`

- **Demographic Parity Diff** : `0.318` | **Ratio acceptation (4/5)** : `0.659` | **Equalized Odds Diff** : `0.526`

| Groupe | n | Défaut réel | Refus [IC 95 %] | TPR | FPR | Coût/demande |
|---|---|---|---|---|---|---|
| F | 5636 | 23% | 39% [37% ; 40%] | 81% | 26% | 0.34 |
| M | 7822 | 16% | 27% [26% ; 28%] | 62% | 20% | 0.36 |
| X | 3349 | 9% | 7% [6% ; 8%] | 28% | 5% | 0.23 |
### Attribut sensible : `Vict Descent`

- **Demographic Parity Diff** : `0.406` | **Ratio acceptation (4/5)** : `0.594` | **Equalized Odds Diff** : `0.773`

| Groupe | n | Défaut réel | Refus [IC 95 %] | TPR | FPR | Coût/demande |
|---|---|---|---|---|---|---|
| A | 397 | 18% | 22% [19% ; 26%] | 63% | 13% | 0.31 |
| B | 2552 | 20% | 38% [36% ; 40%] | 74% | 29% | 0.39 |
| C | 161 | 2% | 0% [0% ; 0%] | 0% | 0% | 0.06 |
| D | 4 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| F | 77 | 0% | 1% [0% ; 4%] | 0% | 1% | 0.01 |
| G | 2 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| H | 6220 | 23% | 41% [39% ; 42%] | 77% | 29% | 0.38 |
| I | 34 | 0% | 3% [0% ; 10%] | 0% | 3% | 0.03 |
| J | 43 | 2% | 0% [0% ; 0%] | 0% | 0% | 0.07 |
| K | 126 | 3% | 1% [0% ; 2%] | 25% | 0% | 0.07 |
| L | 1 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| O | 1019 | 13% | 23% [20% ; 25%] | 55% | 18% | 0.33 |
| P | 9 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| S | 1 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| U | 2 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| V | 35 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |
| W | 2571 | 13% | 17% [16% ; 18%] | 52% | 11% | 0.29 |
| X | 3536 | 9% | 7% [6% ; 8%] | 30% | 5% | 0.24 |
| Z | 17 | 0% | 0% [0% ; 0%] | 0% | 0% | 0.00 |

## 5. Données d'évaluation

- **Jeu de test** : `data/processed/test.csv` (`16807` observations issues du découpage stratifié du Lab 1).
- **Limites statistiques** : Certains sous-groupes de `Vict Descent` et `Vict Sex` comptent moins de 30 observations, élargissant les intervalles de confiance bootstrap à 95 %.

## 6. Données d'entraînement

- **Source et versioning** : `data/processed/train.csv` versionné sous DVC et stocké dans SeaweedFS S3 (`dvc-store`).
- **Qualité et biais historiques** : Présence de valeurs manquantes (`nan`) sur certains attributs démographiques et déséquilibre de classes traité par pondération (`class_weight=balanced`).

## 7. Analyse quantitative

- **Disparités observées** : Des écarts de parité démographique et d'equalized odds apparaissent sur `Vict Age`, `Vict Sex` et `Vict Descent` (certains ratios d'acceptation sont inférieurs au seuil des 4/5 = `0.80`).
- **Comparaison des atténuations** :
  - *Sans l'attribut* (`sans_attribut`) : insuffisant en raison des variables proxies corrélées.
  - *ThresholdOptimizer (coût)* : réduit l'écart d'equalized odds mais utilise explicitement l'attribut sensible au moment de la prédiction.
  - *ExponentiatedGradient (coût)* : n'utilise pas l'attribut en prédiction tout en maintenant le coût métier maîtrisé.
- **Décision** : Aucune mitigation post-traitement différenciée n'est activée en production ; recommandation d'un ré-entraînement *in-processing* sous contrainte validé par le comité de gouvernance.

### Atténuation — `Vict Age` (précision proxy : `0.85`)

| Stratégie | Coût | Δ coût | DP diff | Ratio acc. | EO diff | Attribut en prod |
|---|---|---|---|---|---|---|
| champion | 5446 | +0.0% | 0.296 | 0.67 | 0.457 | oui |
| sans_attribut | 5612 | +3.0% | 0.279 | 0.70 | 0.436 | non |
| threshold_optimizer_accuracy | 8103 | +48.8% | 0.007 | 0.99 | 0.066 | oui |
| threshold_optimizer_cout | 5858 | +7.6% | 0.064 | 0.91 | 0.036 | oui |
| exponentiated_gradient | 5953 | +9.3% | 0.102 | 0.87 | 0.063 | non |
### Atténuation — `Vict Sex` (précision proxy : `0.69`)

| Stratégie | Coût | Δ coût | DP diff | Ratio acc. | EO diff | Attribut en prod |
|---|---|---|---|---|---|---|
| champion | 5446 | +0.0% | 0.318 | 0.66 | 0.526 | oui |
| sans_attribut | 5695 | +4.6% | 0.317 | 0.66 | 0.552 | non |
| threshold_optimizer_accuracy | 8215 | +50.8% | 0.002 | 1.00 | 0.054 | oui |
| threshold_optimizer_cout | 6166 | +13.2% | 0.065 | 0.92 | 0.044 | oui |
| exponentiated_gradient | 6011 | +10.4% | 0.095 | 0.88 | 0.114 | non |
### Atténuation — `Vict Descent` (précision proxy : `0.59`)

| Stratégie | Coût | Δ coût | DP diff | Ratio acc. | EO diff | Attribut en prod |
|---|---|---|---|---|---|---|
| champion | 5446 | +0.0% | 0.394 | 0.61 | 0.772 | oui |
| sans_attribut | 5635 | +3.5% | 0.376 | 0.62 | 0.737 | non |
| threshold_optimizer_accuracy | 8553 | +57.1% | 0.000 | 1.00 | 0.000 | oui |
| threshold_optimizer_cout | 6144 | +12.8% | 0.165 | 0.80 | 0.700 | oui |
| exponentiated_gradient | 6189 | +13.6% | 0.236 | 0.75 | 0.657 | non |

- **Explicabilité SHAP (`LinearExplainer`, espace `log-odds`)** :
1. `weapon_present` : `0.6286`
2. `Crm Cd` : `0.6140`
3. `Part 1-2` : `0.4180`
4. `Premis Cd` : `0.2663`
5. `Rpt Dist No` : `0.1443`
6. `Vict Descent` : `0.1219`
7. `Vict Sex` : `0.0720`
8. `TIME OCC` : `0.0459`
9. `report_delay_days` : `0.0394`
10. `Vict Age` : `0.0299`

## 8. Considérations éthiques

- Les attributs sensibles `Vict Age`, `Vict Sex` et `Vict Descent` reflètent des inégalités historiques de collecte et d'exposition au risque.
- L'analyse contrefactuelle locale (`reports/explanations_local.md`) montre que sur un dossier limite (`demande 28074`, `P(1)=0.613`), la modification d'un seul attribut sensible (`Vict Age`, `Vict Sex` ou `Vict Descent`) peut faire basculer la décision.
- Un faux positif (refus injustifié) pénalise directement l'usager, tandis qu'un faux négatif génère un coût opérationnel élevé.

## 9. Mises en garde

- Ne jamais déployer ce modèle en décision entièrement automatisée sans revue humaine (RGPD art. 22).
- Surveiller en continu la dérive des variables (`CronJob scoring-drift` du Lab 7) et ré-auditer l'équité à chaque changement de `@champion`.
- Documenter explicitement les groupes à faible effectif (`n < 30`) avant toute généralisation.

## 10. Sécurité de la chaîne

- **Image durcie** : `scoring-api:distroless` basée sur `dhi.io/python:3.12-debian13` (sans shell, sans `apt`, utilisateur non-root `65532:65532`) et scannée par Trivy (`reports/trivy_distroless.txt`).
- **Sécurité des artefacts** : Inférence en production au format ONNX déclaratif (`reports/modelscan_onnx.txt` : `No issues found`), détection de code malveillant dans un pickle piégé (`reports/modelscan_pickle.txt` : `CRITICAL` détecté).
- **Moindre privilège Kubernetes** : ServiceAccount dédié `scoring-sa` (`automountServiceAccountToken: false`), Role `scoring-reader` limité à `get` sur `secret/s3-credentials`, synchronisé via External Secrets Operator (`k8s/mlflow-creds-source.yaml`).

## 11. Cadre réglementaire

- **AI Act (Règlement (UE) 2024/1689)** : En usage pédagogique hors marché, le système est exempté ; en déploiement réel d'évaluation de solvabilité ou d'accès à des services essentiels (Annexe III, point 5 b), il est classé **à haut risque** (obligations applicables au 2 décembre 2027 selon le règlement Digital Omnibus (UE) 2026/1744).
- **RGPD (Règlement (UE) 2016/679)** : Articles 13–15 et 22 encadrant les décisions individuelles automatisées et le droit à une explication intelligible des motifs (`reports/explanations_local.md`).
