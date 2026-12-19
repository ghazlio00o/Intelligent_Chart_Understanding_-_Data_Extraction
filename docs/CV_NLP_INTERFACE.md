# Interface Computer Vision vers NLP

Le paquet d’intégration proposé lit un export CV4 et embarque le document **Chart Data v1.0.0** obtenu avec l’adaptateur existant. L’enveloppe versionnée 1.0.0 ajoute les preuves CV à côté du contrat. Les consommateurs historiques continuent de lire les mêmes JSON et CSV. Les coordonnées sont en pixels de l’image source et les index de cellule suivent l’ordre exporté. [Contrat commun](CHART_DATA_CONTRACT.md) · [Adaptateur du paquet](../cv/contracts/nlp_bundle.py)

| Donnée | Où la retrouver |
|---|---|
| Identifiant et type | chart_data.chart_id, chart_data.chart_type |
| Orientation | cv_evidence.orientation |
| Titre et labels | cv_evidence.title si fourni, ocr_texts avec coordonnées et confiance, categories, series et libellés bruts et normalisés des cellules |
| Valeur brute, normalisée, unité et facteur | chart_data.cells[].value. raw_export_value préserve la valeur sérialisée par CV4. multiplier et scale_applied indiquent le facteur et son application. |
| Calibration et régions sources | cv_evidence.calibration, calibration_trace, endpoint_pixel, pixel_value_uncertainty et chart_data.cells[].geometry |
| Statut, ambiguïté et abstention | chart_data.status, chart_data.cells[].status et abstention_reason. cv_evidence.cells[].identity_ambiguity et numeric_lookup_eligible signalent les lignes à examiner. |
| Provenance | chart_data.cells[].provenance, export d’origine et SHA-256 de l’export et de l’image lorsque disponible |

Une valeur absente reste JSON null. Un zéro explicite reste numérique. Une magnitude à unité inconnue peut rester dans le contrat et désactive l’indicateur de consultation numérique. Une clé composite dupliquée garde toutes ses lignes avec un signal d’ambiguïté. Les séries sans nom dans un graphique comportant plusieurs identifiants techniques ne sont pas utilisables comme clés de requête. L’indicateur d’éligibilité décrit la preuve disponible pour une cellule et doit être précédé d’un contrôle du périmètre du graphique. Il ne garantit ni l’exactitude du numéro extrait ni l’exhaustivité du tableau. Une comparaison ou une agrégation exige des unités compatibles et toutes les cellules nécessaires. En cas de preuve insuffisante, restituer une abstention traçable.

## Compatibilité avec les consommateurs du dépôt

- **VisionTapas** lit un CSV au nom de l’image, une image PNG et les questions JSON indexées par image. Il convertit les cellules de la table en chaînes avant tokenisation. Le JSON du Jour 8 nécessite un adaptateur et une validation des cellules utilisées par la réponse. Le CSV seul perd les distinctions de statut et de provenance. [Chargeur d’inférence](../Models/VisionTapas/data/inference_dataset.py)
- **T5** attend une colonne textuelle qui concatène question et table aplatie et une colonne de réponse pour son pipeline de données. Le format ne transmet pas les preuves CV structurées. Le futur adaptateur doit conserver les index de cellule et filtrer les réponses à partir des preuves. [Documentation T5](../Models/T5/README.md) · [Script T5](../Models/T5/run_T5.py)
- **VL-T5** possède ses chemins d’inférence par image et jeu de questions. Aucun consommateur direct du contrat CV4 v1.0.0 n’a été trouvé dans le dépôt. [Inférence VL-T5](../Models/VL-T5/src/vqa_inference.py) · [Scripts image](../Models/VL-T5/inference/README.md)

Le Jour 8 valide le chargement du paquet et du contrat, pas l’inférence NLP. Le pilote recommandé emploie D4 gelé après vérification de la structure, sans variantes expérimentales activées.
