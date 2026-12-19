# Architecture Chart2Data

## Flux d’inférence

```text
Image RGB
  ├─ CV1 preprocessing.py : validation, gris, CLAHE, débruitage, seuillage
  ├─ CV2 chart_classifier.py : ResNet18 et checkpoint local → type + probabilités
  ├─ CV3 ocr_extraction.py : EasyOCR → textes visibles, boîtes, confiances
  └─ CV4 chart_data_extractor.py
       ├─ bar_extractor.py : rectangles, orientation, catégories, séries, calibration
       └─ extraction.json + data.csv + table.csv + detected_elements.png
```

CV4 relit les caches OCR uniquement si leur SHA256 source correspond à l’image. Les résultats exportés gardent la source du cache, le checkpoint, les hypothèses, erreurs et abstentions. Les tables CSV et annotations ChartQA ne sont chargées que par les évaluateurs après production des prédictions.

## Responsabilités

- `cv/preprocessing.py` (CV1) : lecture sûre de l’image native, gris, CLAHE, filtre bilatéral et seuillage adaptatif. Les versions prétraitées sont des sorties diagnostiques; l’OCR garde accès à l’image originale.
- `cv/chart_classifier.py` (CV2) : prétraitement 224×224, ResNet18 avec tête quatre classes, chargement contrôlé du checkpoint. Le modèle utilisé en production est `models_cv2/resnet18_20261117_010609_069660.pt`.
- `cv/ocr_extraction.py` (CV3) : initialisation EasyOCR locale sans téléchargement automatique, lecture des variantes, fusion spatiale, coordonnées et confiances; estimation géométrique des rôles textuels.
- `cv/bar_extractor.py` (CV4) : segmentation par couleur/composantes, groupement par base, lecture de catégories/légendes, calibration affine, conversion des bords en valeurs. Phase 2B y ajoute lecture OCR ciblée des légendes, filtrage adaptatif des barres petites et zéro confirmé.
- `cv/chart_data_extractor.py` : orchestration CV2–CV4, abstention sur types non activés, création JSON/CSV/overlay. `--horizontal` autorise les barres horizontales.
- `cv/benchmark/ground_truth.py`, `metrics.py`, `evaluator.py` : normalisation des tables et scoring après prédiction.

## Modèles et données

- Checkpoint ResNet18 local CV2 : entraîné sur les annotations ChartQA locales. Les poids ImageNet sont présents dans `models_cv2/torch_cache/checkpoints/` pour le test technique.
- EasyOCR 1.7.2, anglais, poids locaux `models_cv3/easyocr/weights/`; le runtime Phase 3 utilise `download=False`.
- Révision d’annotations : `af8b6f5c08c95085271561c2a3f9d15f2b5a9031` sous `annotations_cv2/`.

## Comparaison des implémentations

`cv/benchmark/phase3_runner.py` importe le détecteur initial depuis le commit pré-Phase 2B `0ba3618227f2076183de86bfac771c021352a3b3`, puis recharge le détecteur Phase 2B du workspace. Les deux branches reçoivent les mêmes quatre chemins d’image, un checkpoint identique, et le même OCR fraîchement calculé. Le JSON de run contient les SHA256 et chemins de ces entrées.
