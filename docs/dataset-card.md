# Dataset card — lapd-crime-clearance

- **Nom :** `lapd-crime-clearance` | **Source :** LA Open Data | **Licence :** CC0 1.0 | **DVC MD5 :** `655ac74f25346cd016bcb1bcaf4d2ff2`
- **Volume :** 84 035 lignes x 14 colonnes (13 features + cible `cleared`, classe positive `1` = 17 %)

## 1. Motivation
Jeu tabulaire LAPD (2020-2023) pour démontrer une chaîne MLOps reproductible avec équité et explicabilité.

## 2. Composition
6 numériques (`TIME OCC`, `Vict Age`, `LAT`, `LON`, `report_delay_days`, `weapon_present`) et 7 catégorielles (`AREA`, `Rpt Dist No`, `Part 1-2`, `Crm Cd`, `Vict Sex`, `Vict Descent`, `Premis Cd`).

## 3. Attributs sensibles
`Vict Age` (`<25`/`>=25`), `Vict Sex` (`M`/`F`/`X`), `Vict Descent` (disparités auditée au Lab 8).

## 4. Collecte et biais connus
Biais de signalement et petits effectifs (`n < 30`) sur certaines catégories de `Vict Descent`.

## 5. Prétraitement
Imputation médiane/fréquente, standardisation et OneHotEncoder dans `src/dataset_config.py`, split stratifié 80/20.

## 6. Usages
Aide à la décision sous supervision humaine obligatoire (matrice de coûts : FN=3, FP=1).

## 7. Distribution et maintenance
Données versionnées sous DVC sur SeaweedFS S3 ; dérive surveillée par Evidently.

## Citation
Los Angeles Police Department (2024). Crime Data from 2020 to 2024.

## 8. Détails des variables et validation

- **Variables numériques (6)** :
  - `TIME OCC` : heure de signalement (`hhmm`)
  - `Vict Age` : âge de la victime (`<= 0` imputé)
  - `LAT` et `LON` : coordonnées arrondies à 2 décimales
  - `report_delay_days` : délai en jours entre incident et signalement
  - `weapon_present` : indicateur binaire présence d'arme (`0`/`1`)
- **Variables catégorielles (7)** : `AREA`, `Rpt Dist No`, `Part 1-2`, `Crm Cd`, `Vict Sex`, `Vict Descent`, `Premis Cd`.
- **Contrôles qualité** : schéma, plages de valeurs, détection de dérive PSI (`Lab 3` et `Lab 7`).
