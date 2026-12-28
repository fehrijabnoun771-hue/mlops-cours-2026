# ADR-0001 — Choisir ROC AUC et calibrer le seuil sur le coût métier

- **Statut :** accepté
- **Date :** 2026-12-28
- **Auteur(s) :** @fehrijabnoun771-hue
- **Relu par :** @fehrijabnoun771-hue
- **Périmètre :** socle (Lab 1/3)

## Contexte
Contrainte de reproductibilité, de coût métier (FN=3, FP=1) et de ressources CPU WSL2.

## Options envisagées
| Option | Avantages | Inconvénients |
|---|---|---|
| Option retenue | Répond aux contraintes du socle et passe les gates | Compromis documenté |
| Statu quo | Plus simple | Moins performant ou moins sécurisé |

## Décision
Nous retenons roc_auc pour la promotion et calibrons le seuil à 0.6134 avec class_weight=balanced (coût 5446, TPR 67 %, FPR 19 %).

## Conséquences
- **Positives :** validé automatiquement par check.sh.
- **Négatives / dette acceptée :** suivi continu requis en production.
- **Vérification :** make check-m10.
