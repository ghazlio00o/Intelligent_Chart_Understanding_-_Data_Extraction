# Benchmark d'extraction CV4

Outils d'évaluation indépendants de `bar_extractor.py` et de `chart_data_extractor.py`.
Le paquet importe les tables ChartQA uniquement après que les prédictions existent.

## Fichiers

- `dataset_builder.py` : manifeste versionné, hash SHA-256 des pixels RGB décodés, références normalisées de développement/validation; référence numérique finale laissée scellée. Les partitions sont dédupliquées par hash, priorité au split `test` puis `val` puis `train`.
- `ground_truth.py` : tables CSV, format long `chart_id/category/series/value/unit`; préserve le texte brut. L'unité vient du suffixe CSV ou des glyphes explicites des graduations d'axe dans l'annotation officielle. Les champs `models[].x/y/value` ne servent pas à créer la référence.
- `metrics.py` : appariement exact après normalisation Unicode, casse et espaces; marqueur final `*` ignoré. Les doublons de clé sont ambigus et non appariés. Une série technique unique `series_N` peut correspondre à l'unique série de référence.
- `evaluator.py` : évalue des exports CV4 déjà existants sans exécuter/modifier CV4. Les erreurs numériques et MAPE sont par unité; MAE/RMSE/NRMSE regroupées ne sont pas produites à travers des unités incompatibles.
- `test_benchmark.py` : tests synthétiques de correspondance, ambiguïtés, unités et métriques.

## Environnement constaté

Au 2026-11-29, `.venv/Scripts/python.exe` est absente. `python` et `python3` résolvent vers les alias WindowsApps, dont le lancement a échoué avec `ResourceUnavailable`. `py` n'est pas exposé par `Get-Command`. Aucune version Python, PyTorch, OpenCV, EasyOCR ou CUDA n'a donc pu être mesurée dans cet environnement. Aucun paquet n'a été installé. Les versions citées dans `README_CV2.md`/`README_CV3.md` sont des résultats historiques d'un autre environnement, pas un état actuel vérifié.

Le builder et l'évaluateur ne nécessitent pas PyTorch, OpenCV ou EasyOCR; ils ont besoin de Python 3.10+ (syntaxe de type union), Pillow pour le hash RGB et la bibliothèque standard. Les tests n'ont pas pu être lancés ici. Avec un Python existant et Pillow :

```powershell
python --version
python -m unittest discover -s cv/benchmark -p "test_*.py" -v
python cv/benchmark/dataset_builder.py --root . --output cv/benchmark/partitions.json
```

Pour comparer les prédictions historiques CV4, l'exécution doit écrire dans un nouveau dossier absent :

```powershell
python cv/benchmark/evaluator.py --root . `
  --predictions results/cv4/evaluation_20261117_021431_590936 `
  --output results/benchmark/historical_cv4_v1 `
  --parameters-json results/benchmark/cv4_parameters.json `
  --ocr-cache-version "legacy-cache; parameters not fully versioned"
```

After freezing the extractor and parameters, run predictions for manifest IDs in `final_test`, then evaluate only that sealed partition:

```powershell
python cv/benchmark/evaluator.py --root . `
  --predictions results/cv4/final_test_predictions_v1 `
  --output results/benchmark/final_test_v1 `
  --partition final_test --confirm-final-test `
  --parameters-json results/benchmark/frozen_parameters_v1.json
```

`--confirm-final-test` is required so a development run cannot accidentally read the sealed numeric references. The evaluator checks IDs against `partitions.json` before loading their tables.

Pour produire une nouvelle prédiction, utiliser les commandes documentées dans `cv/README_CV4.md`, sauvegarder le résultat dans un dossier immuable, puis donner ce dossier à l'évaluateur. L'évaluateur ne modifie jamais ces fichiers.

## Fuites et partitions

Le builder exclut tout identifiant présent dans un artefact ou manifeste historique CV4. Le split ChartQA `test` a toutefois déjà été évalué par le classificateur CV2 (rapport d'accuracy sur 1 509 images); cette exposition du composant amont est consignée dans `partitions.json`. Les références numériques du `final_test` ne sont pas copiées dans le manifeste. Ce test est indépendant des ajustements d'extraction CV4 détectés, mais ne constitue pas une évaluation totalement vierge de toute la chaîne. Pour une indépendance stricte end-to-end, il faut un corpus privé inédit ou entraîner/sélectionner le classificateur sans aucun accès au futur test.

Le générateur n'a pas pu créer `partitions.json` pendant cette mission faute d'interpréteur Python démarrable. Il est donc fourni sous forme d'outil prêt à exécuter; les tailles finales des partitions ne sont pas prétendues connues. Les comptes source vérifiés par identifiant : train 18 317 images/tables/annotations, validation 1 056/1 056/1 056, test 1 509/1 509/1 509. Les tailles après déduplication/exclusion nécessitent l'exécution du builder.

## Portée du matching

Le matching strict n'utilise jamais les valeurs numériques pour trouver une paire. Cela évite de choisir l'étiquette qui rend l'erreur la plus faible. Il peut donner une couverture plus basse que l'ancien `evaluate_extraction.py`, qui autorise une similarité textuelle unique `>=0.92` avec un écart minimal `>0.04`. Les chiffres ne sont donc pas interchangeables sans exécuter les deux protocoles et rapporter leur méthode. Les annotations officielles peuvent contenir des modèles géométriques et valeurs par série, mais elles ne sont pas supposées exactes; la table CSV sous-jacente est la référence numérique principale.
