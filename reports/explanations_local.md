# Explications individuelles — lapd-crime-clearance, modèle v3

Seuil de refus : P(1) >= 0.613.

## refus_net — demande 11127 : P(1) = 0.951 → REFUS

Principaux motifs défavorables :

- Crm Cd = 901 (+1.59)
- weapon_present = 1 (+0.79)
- Premis Cd = 502 (+0.52)

Principaux éléments favorables :

- AREA = 1 (-0.02)
- LON = -118.24 (-0.01)

Test contrefactuel (un seul attribut sensible modifié) : aucun.

![waterfall](shap_waterfall_refus_net.png)

## acceptation_nette — demande 19374 : P(1) = 0.003 → ACCORD

Principaux motifs défavorables :

- Vict Sex = X (+0.06) [attribut sensible]
- Vict Age = nan (+0.00) [attribut sensible]
- LON = -118.23 (+0.00)

Principaux éléments favorables :

- report_delay_days = 1220 (-3.31)
- Crm Cd = 420 (-0.61)
- weapon_present = 0 (-0.53)

Test contrefactuel (un seul attribut sensible modifié) : aucun.

![waterfall](shap_waterfall_acceptation_nette.png)

## cas_limite — demande 28074 : P(1) = 0.613 → ACCORD

Principaux motifs défavorables :

- weapon_present = 1 (+0.79)
- Part 1-2 = 2 (+0.49)
- Vict Descent = H (+0.10) [attribut sensible]

Principaux éléments favorables :

- Crm Cd = 624 (-0.11)
- Vict Sex = M (-0.10) [attribut sensible]
- Premis Cd = 203 (-0.07)

Test contrefactuel (un seul attribut sensible modifié) : Vict Age -> <25, Vict Age -> nan, Vict Sex -> F, Vict Sex -> X, Vict Descent -> O.

![waterfall](shap_waterfall_cas_limite.png)

