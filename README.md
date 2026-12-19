# Chart2Data

Chart2Data extrait des données de graphiques à barres et répond à des questions en français ou en anglais. Le pipeline combine classification, OCR, géométrie des barres et calibration des axes. Les courbes et secteurs restent hors du périmètre de l’extraction numérique.

**Branche de revue.** Le runtime CV historique reste bloqué par l’audit de sécurité. Ne pas installer les anciennes dépendances ni charger les poids existants. La branche ne fournit aucun nouvel environnement, modèle ou jeu de données. Les tests ci-dessous utilisent un interpréteur déjà approuvé.

## Questions sur un export CV4

Depuis la racine, avec Python et Pillow disponibles, utiliser uniquement des fichiers locaux de confiance. Indiquer explicitement l’image source pour éviter de suivre le chemin contenu dans l’export.

```sh
python -B -m cv.qa --export extraction.json --source-image chart.png --review review.json --question 'Valeur "Atlas"'
```

La revue contient l’empreinte SHA-256 de l’image (`image_sha256`), sa structure (`structure`) et une justification visuelle (`evidence`). Les agrégats complets exigent aussi les identités visibles. Voir les [cas de test](cv/test_day9_qa.py).

La CLI vérifie l’image, les boîtes, les catégories et les graduations avant de rendre une réponse chiffrée. Elle s’abstient notamment si une série groupée ne peut pas être reliée à son symbole. Les contrôles de cohérence ne prouvent ni l’authenticité de la revue ni la fidélité de l’OCR aux pixels. En Python, appeler explicitement [enforce_visual_evidence](cv/qa/visual_evidence.py) après `run_export` pour appliquer ces contrôles.

## Validation

```sh
python -B -m unittest cv.contracts.test_contracts cv.benchmark.test_benchmark cv.benchmark.test_day6_evaluation cv.benchmark.test_matcher_v2
```

Les tests de rejeu des jours 9 et 11 utilisent des exports locaux non distribués sous `results/benchmark/`. Le jour 11 vérifie notamment les abstentions en cas d’image incohérente ou de calibration instable. Une évaluation indépendante depuis les pixels reste nécessaire.

## Documentation

- [Architecture CV](ARCHITECTURE.md) et [documentation ChartQA amont](CHARTQA_UPSTREAM_README.md)
- [Contrat Chart Data](docs/CHART_DATA_CONTRACT.md) et [interface CV–NLP](docs/CV_NLP_INTERFACE.md)
- [Benchmark](cv/benchmark/README.md), [appariement](docs/MATCHER_V2_PROTOCOL.md) et [protocole indépendant](docs/FINAL_EVALUATION_PROTOCOL.md)
