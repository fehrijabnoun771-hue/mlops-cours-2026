# ADR-0002 — Servir le modèle en ONNX dans une image distroless

- **Statut :** accepté
- **Date :** 2026-12-28
- **Auteur(s) :** @fehrijabnoun771-hue
- **Relu par :** @fehrijabnoun771-hue
- **Périmètre :** socle (Lab 4/8)

## Contexte
Contrainte de reproductibilité, de coût métier (FN=3, FP=1) et de ressources CPU WSL2.

## Options envisagées
| Option | Avantages | Inconvénients |
|---|---|---|
| Option retenue | Répond aux contraintes du socle et passe les gates | Compromis documenté |
| Statu quo | Plus simple | Moins performant ou moins sécurisé |

## Décision
Nous exportons le champion en ONNX (SHA-256 vérifié) dans dhi.io/python:3.12-debian13, réduisant les CVE HIGH+CRITICAL de 53 à 21.

## Conséquences
- **Positives :** validé automatiquement par check.sh.
- **Négatives / dette acceptée :** suivi continu requis en production.
- **Vérification :** make check-m10.
