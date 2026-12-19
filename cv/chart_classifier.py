"""ResNet18 couleur pour CV2. Une tête non entraînée ne constitue pas un classificateur."""
from pathlib import Path
import argparse
import hashlib
import json
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['v_bar', 'h_bar', 'line', 'pie']
ARCHITECTURE = 'resnet18'
IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PRETRAINED_WEIGHTS = models.ResNet18_Weights.IMAGENET1K_V1
# Cache limité au nouveau dossier CV2, sans écriture dans les modèles existants.
torch.hub.set_dir(str(ROOT / 'models_cv2' / 'torch_cache'))


def image_transform():
    # Pas de crop : garder les axes et légendes. Resize déforme le ratio d'origine.
    return transforms.Compose([transforms.Resize(IMAGE_SIZE), transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def load_image(path):
    with Image.open(path) as image:
        return image_transform()(image.convert('RGB'))


def build_model(classes=CLASSES, pretrained=True):
    model_factory = getattr(models, ARCHITECTURE)
    model = model_factory(weights=PRETRAINED_WEIGHTS if pretrained else None)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    return model


def validate_checkpoint_classes(checkpoint_classes):
    if not isinstance(checkpoint_classes, (list, tuple)):
        raise ValueError('Le checkpoint doit contenir la liste ordonnée des classes.')
    if list(checkpoint_classes) != CLASSES:
        raise ValueError(f"Ordre/classes du checkpoint incompatible : {checkpoint_classes!r} ; attendu : {CLASSES!r}")
    return list(checkpoint_classes)


def validate_output_shape(output, num_classes):
    shape = getattr(output, 'shape', None)
    if shape is None or len(shape) != 2 or shape[1] != num_classes:
        raise ValueError(f'Sortie modèle attendue de forme (batch, {num_classes}), reçue : {shape!r}')
    return shape


def validate_probabilities(probabilities, classes=CLASSES):
    """Valide les probabilités d'une inférence portant sur une image unique."""
    classes = validate_checkpoint_classes(classes)
    validate_output_shape(probabilities, len(classes))
    if probabilities.shape[0] != 1:
        raise ValueError(f'Une image est attendue (forme (1, 4)), reçu : {tuple(probabilities.shape)!r}')
    if not torch.isfinite(probabilities).all():
        raise ValueError('Les probabilités contiennent NaN ou une valeur infinie.')
    if torch.any(probabilities < 0) or torch.any(probabilities > 1):
        raise ValueError('Les probabilités doivent être comprises entre 0 et 1.')
    if not torch.allclose(probabilities.sum(dim=1), torch.ones(1, device=probabilities.device,
                           dtype=probabilities.dtype), rtol=1e-5, atol=1e-5):
        raise ValueError('La somme des probabilités doit être égale à 1.')
    return probabilities


def predict_chart(model, image_batch, classes=CLASSES):
    """Inférence contrôlée pour une image; retourne le label et les probabilités ordonnées."""
    classes = validate_checkpoint_classes(classes)
    logits = model(image_batch)
    validate_output_shape(logits, len(classes))
    if logits.shape[0] != 1:
        raise ValueError(f'Une image est attendue (forme (1, 4)), reçu : {tuple(logits.shape)!r}')
    if not torch.isfinite(logits).all():
        raise ValueError('Les logits du classifieur contiennent NaN ou une valeur infinie.')
    probabilities = validate_probabilities(logits.softmax(dim=1), classes)
    values = probabilities[0].tolist()
    return classes[probabilities.argmax(dim=1).item()], dict(zip(classes, values))


def validate_classification(classification, classes=CLASSES):
    """Valide une prédiction déjà calculée avant sa réutilisation par un composant aval."""
    classes = validate_checkpoint_classes(classes)
    if not isinstance(classification, dict) or set(classification) != {'chart_type', 'probabilities'}:
        raise ValueError('La classification réutilisée doit contenir chart_type et probabilities.')
    supplied = classification['probabilities']
    if not isinstance(supplied, dict) or list(supplied) != classes:
        raise ValueError(f'L’ordre des probabilités doit être {classes!r}.')
    values = torch.tensor([[supplied[name] for name in classes]], dtype=torch.float64)
    validate_probabilities(values, classes)
    expected = classes[values.argmax(dim=1).item()]
    if classification['chart_type'] != expected:
        raise ValueError(f"Type {classification['chart_type']!r} incompatible avec les probabilités ({expected!r}).")
    return expected, dict(zip(classes, values[0].tolist()))


def validate_model_head(model, num_classes):
    output_features = getattr(getattr(model, 'fc', None), 'out_features', None)
    if output_features != num_classes:
        raise ValueError(f'Tête modèle attendue avec {num_classes} sorties, reçue : {output_features!r}')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def resolve_checkpoint_path(path):
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    candidate = candidate.resolve()
    if candidate.is_file():
        return candidate
    # Historical reports may contain an absolute path from the former machine.
    local_copy = (ROOT / 'models_cv2' / candidate.name).resolve()
    if local_copy.is_file():
        return local_copy
    return candidate


def load_checkpoint(path, device='cpu'):
    checkpoint_path = resolve_checkpoint_path(path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not checkpoint.get('trained', False):
        raise ValueError('Checkpoint technique non entraîné : prédiction métier interdite.')
    classes = validate_checkpoint_classes(checkpoint.get('classes'))
    model = build_model(classes, pretrained=False)
    validate_model_head(model, len(classes))
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--image', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    model, checkpoint = load_checkpoint(args.checkpoint)
    torch.set_num_threads(4)
    predictions = []
    with torch.inference_mode():
        for path in args.image:
            prediction, probabilities = predict_chart(model, load_image(path).unsqueeze(0), checkpoint['classes'])
            predictions.append({'image': str(path), 'prediction': prediction,
                                'probabilities': probabilities})
    print(json.dumps(predictions, indent=2))


if __name__ == '__main__':
    main()
