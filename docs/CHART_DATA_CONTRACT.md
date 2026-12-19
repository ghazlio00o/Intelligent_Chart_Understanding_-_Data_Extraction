# Chart Data Schema v1.0.0

Le contrat se trouve dans `cv/contracts/`, à côté des extracteurs et indépendamment du benchmark. Le schéma JSON décrit le document. Le validateur Python applique les contraintes déclarées et vérifie la cohérence entre valeur, unité, preuve, abstention et boîte. Il utilise la bibliothèque standard.

Une cellule conserve le graphique qui la contient, les libellés catégorie–série bruts et normalisés, l’identifiant de série technique, la valeur brute, la valeur numérique normalisée et les preuves. Le champ de provenance contient la source, l’index de ligne et, le cas échéant, le SHA-256 **de l’image source**. La géométrie facultative est une boîte `[x1,y1,x2,y2]` en pixels. Une confiance nullable vaut pour la cellule. Les probabilités de classification CV2 et les confiances OCR ne deviennent pas automatiquement des confiances de cellule. La méthode accepte CV4, DePlot, hybride et autres producteurs. Le type accepte notamment les courbes, dont l’abscisse peut être portée par le libellé de catégorie. Le format ne résout ni ne supprime les lignes dupliquées.

## Conventions

| Grandeur | Valeur numérique et preuve |
|---|---|
| Pourcentage | `5 %` devient `value=5, unit=percent`. Le passage à une proportion exige une conversion explicite. |
| Proportion | `0.05` avec preuve de proportion devient `value=0.05, unit=proportion`. La magnitude seule n’identifie pas cette unité. |
| Points de pourcentage | `2 pp` devient `value=2, unit=percentage_point`. C’est une différence de pourcentages. |
| Devises | Codes explicites (USD, CAD, AUD, NZD, EUR, GBP) et symbole € reconnu comme EUR. Dollar et livre sans preuve de devise restent ambigus. Un symbole et un code incompatibles constituent un conflit. |
| Multiplicateur | Le nombre normalisé est en échelle de base. `multiplier` conserve le facteur explicite et `scale_applied` indique si cette opération l’a appliqué. Aucun facteur implicite n’est inscrit, donc `null` signifie « facteur non documenté ». `input_basis="base"` empêche une seconde application. |
| K, M, B | Demander un dictionnaire de symboles justifié par le contexte explicite du producteur. Les mots `thousand`, `million`, `billion` en suffixe numérique sont reconnus. Les dénominateurs de taux n’entrent pas dans ce traitement de suffixe. |
| Formats locaux | Les groupements cohérents sont acceptés. `1,234` et `1.234` restent ambigus sans séparateur décimal déclaré. Les séparateurs ne sont pas devinés à partir de la plage de valeurs. |
| Incertitude | Une valeur absente ou non désambiguïsée reste `null` avec un statut. Une unité inconnue, ambiguë ou contradictoire reste `null`, même si la valeur est disponible. Le zéro explicite reste numérique. Les preuves contradictoires restent consultables. |

Les libellés normalisés utilisent NFKC, casefold et espaces réduits, en conservant les marqueurs. Le traitement de l’astérisque terminal propre au Matcher V2 reste dans le benchmark. Les preuves sont identifiées par source et texte ou métadonnée enregistrée. Les fabricants futurs peuvent joindre les preuves visuelles pertinentes à la source de provenance. Les taux complexes restent à modéliser avant conversion automatique.

```python
from cv.contracts.cv4_adapter import read_cv4
from cv.contracts.normalization import normalize_value, unit_evidence

proof = unit_evidence("axis_title", "Revenue in million euros", unit="EUR", multiplier=1_000_000)
cell_value = normalize_value("2 M", evidence=[proof], scale_symbols={"M": 1_000_000})
chart = read_cv4("path/to/extraction.json")
```

L’adaptateur n’accepte que les données de l’export historique. Il préserve la magnitude déjà calculée, la source et les libellés disponibles. Les 40 exports P2.3 ont été adaptés en mémoire et toutes leurs valeurs d’origine ont été retrouvées. Le diagnostic de référence utilise un programme séparé. Aucun moteur, matcher ou script d’inférence n’a été raccordé au contrat dans cette mission.

[Schéma JSON](../cv/contracts/chart_data_schema.json) · [Normaliseur](../cv/contracts/normalization.py) · [Adaptateur CV4](../cv/contracts/cv4_adapter.py)
