"""Évaluation exclusivement sur le split test d'un checkpoint supervisé."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from chart_classifier import (ROOT, load_checkpoint, load_image, portable_path, sha256_file,
                              resolve_checkpoint_path, validate_checkpoint_classes,
                              validate_model_head, validate_output_shape)
from prepare_cv2 import read_labels


def detailed_prediction(row, logits, classes, checkpoint_id, checkpoint_sha256):
    validate_output_shape(logits, len(classes))
    true_label = row['label']
    if true_label not in classes:
        raise ValueError(f"Label réel absent de l'ordre des classes : {true_label!r}")
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
    predicted_index = int(logits.argmax(dim=1).item())
    return {
        'image': row['image'],
        'true_label': true_label,
        'prediction': classes[predicted_index],
        'probabilities': {name: float(probability) for name, probability in zip(classes, probabilities)},
        'checkpoint_id': checkpoint_id,
        'checkpoint_sha256': checkpoint_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    args = parser.parse_args()
    from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

    torch.set_num_threads(4)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    try:
        model, checkpoint = load_checkpoint(checkpoint_path)
        classes = validate_checkpoint_classes(checkpoint.get('classes'))
        validate_model_head(model, len(classes))
    except (OSError, ValueError) as error:
        parser.exit(1, f'Évaluation bloquée : {error}\n')
    checkpoint_id = checkpoint_path.name
    checkpoint_sha256 = sha256_file(checkpoint_path)
    # Revalide provenance et doublons de tout le manifeste d'entraînement.
    import csv
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        manifest = Path(temporary) / 'labels.csv'
        with manifest.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['image', 'split', 'label', 'annotator'])
            writer.writeheader()
            writer.writerows(checkpoint['rows'])
        rows, image_hashes = read_labels(manifest, return_hashes=True)
    if checkpoint.get('image_hashes') != image_hashes:
        raise ValueError('Images modifiées depuis l’entraînement, évaluation interrompue')
    tests = [r for r in rows if r['split'] == 'test']
    truth, predicted, detailed = [], [], []
    class_to_index = {name: index for index, name in enumerate(classes)}
    with torch.inference_mode():
        for row in tests:
            logits = model(load_image(ROOT / row['image']).unsqueeze(0))
            validate_output_shape(logits, len(classes))
            truth.append(class_to_index[row['label']])
            predicted.append(int(logits.argmax(1).item()))
            detailed.append(detailed_prediction(row, logits, classes, checkpoint_id, checkpoint_sha256))
    output = ROOT / 'results/cv2' / datetime.now().strftime('test_%Y%m%d_%H%M%S_%f')
    output.mkdir()
    metrics = {'split': 'test', 'n': len(tests), 'class_order': classes,
               'accuracy': accuracy_score(truth, predicted),
               'classification_report': classification_report(truth, predicted, labels=list(range(len(classes))),
                    target_names=classes, output_dict=True, zero_division=0)}
    metrics['checkpoint'] = portable_path(checkpoint_path)
    metrics['checkpoint_id'] = checkpoint_id
    metrics['checkpoint_sha256'] = checkpoint_sha256
    metrics['selected_epoch'] = checkpoint['epoch']
    (output / 'predictions.json').write_text(json.dumps([
        {'image': row['image'], 'true_label': classes[a], 'prediction': classes[b]}
        for row, a, b in zip(tests, truth, predicted)], indent=2), encoding='utf-8')
    (output / 'predictions_with_probabilities.json').write_text(json.dumps(detailed, indent=2), encoding='utf-8')
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    ConfusionMatrixDisplay.from_predictions(truth, predicted, labels=list(range(len(classes))), display_labels=classes)
    plt.tight_layout()
    plt.savefig(output / 'confusion_matrix.png')
    plt.close()
    for correct in (True, False):
        examples = [i for i, (a, b) in enumerate(zip(truth, predicted)) if (a == b) == correct][:6]
        if not examples:
            continue
        fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 4), squeeze=False)
        for ax, i in zip(axes[0], examples):
            with Image.open(ROOT / tests[i]['image']) as image:
                ax.imshow(image.convert('RGB'))
            ax.set_title(f'Vrai : {classes[truth[i]]}\nPrédit : {classes[predicted[i]]}')
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(output / ('correct.png' if correct else 'incorrect.png'))
        plt.close(fig)
    print(json.dumps(metrics, indent=2))
    print(f'Résultats test : {output}', flush=True)


if __name__ == '__main__':
    main()
