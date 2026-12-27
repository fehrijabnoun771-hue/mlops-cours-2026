# Rapport de conformité AI Act et RGPD : scoring-model

## 1. Classification du risque
Projet pédagogique, sans mise sur le marché. En usage réel, la catégorie dépend de la finalité exacte et doit être qualifiée au regard de l’Annexe III du règlement (UE) 2024/1689. Obligations Annexe III reportées au 2 décembre 2027. Le RGPD s’applique aux données personnelles.

## 2. Obligations et mesures
- Art. 9, risques : audit d’équité et comparaison des atténuations.
- Art. 10, données : versioning DVC et analyse des proxies.
- Art. 11, documentation : model-card/model-card.md.
- Art. 12, journalisation : à vérifier.
- Art. 13, transparence : explications SHAP.
- Art. 14, contrôle humain : revue humaine à formaliser.
- Art. 15, robustesse et sécurité : image distroless, Trivy, ModelScan.

## 3. Preuves
- reports/fairness_baseline.json et reports/fairness_mitigated.json
- reports/shap_importance.json et reports/explanations_local.md

## 4. Écarts identifiés
- Des ratios d’acceptation sont inférieurs à 0,80.
- Les groupes sensibles restent partiellement prédictibles par des proxies.
- Gouvernance formelle et recours humain non démontrés.

## 5. Recommandations
- Réaliser une AIPD (RGPD art. 35) et évaluer le besoin d’une FRIA (AI Act art. 27).
- Mettre en place une revue humaine et un recours.
- Réentraîner sous contrainte d’équité et suivre les métriques par groupe.
