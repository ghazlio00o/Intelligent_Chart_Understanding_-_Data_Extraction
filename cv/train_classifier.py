"""Transfert d'apprentissage supervisé ; refuse les labels absents."""
import argparse
import json
import random
import hashlib
import time
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torchvision
import PIL
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from chart_classifier import (ARCHITECTURE, CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                              PRETRAINED_WEIGHTS, ROOT, build_model, load_image, portable_path,
                              sha256_file)
from prepare_cv2 import read_labels

TRAIN_SEED = 42
TORCH_NUM_THREADS = 4
DATALOADER_WORKERS = 0
LEARNING_RATE = 0.001
USE_PRETRAINED_WEIGHTS = True


class Charts(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return load_image(ROOT / row['image']), CLASSES.index(row['label'])


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=ROOT / 'results/cv2/official_labels.csv',
                        help='Manifeste CSV validé (officiel par défaut ; fournir explicitement le CSV manuel si nécessaire).')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-per-class', type=int, help='Essai limité par classe pour train et val uniquement')
    parser.add_argument('--cache-features', action='store_true', help='Calculer une seule fois le backbone gelé')
    return parser


def collect_run_metadata(args, model, optimizer, criterion, device, run_started_at, pretrained_used):
    weight_filename = Path(PRETRAINED_WEIGHTS.url.rsplit('/', 1)[-1]).name
    weight_path = Path(torch.hub.get_dir()) / 'checkpoints' / weight_filename
    weight_sha256 = sha256_file(weight_path) if pretrained_used and weight_path.is_file() else None
    manifest_path = args.labels.expanduser().resolve()
    return {
        'run_started_at_utc': run_started_at.isoformat(timespec='seconds').replace('+00:00', 'Z'),
        'python_version': sys.version,
        'python_implementation': platform.python_implementation(),
        'platform': platform.platform(),
        'pytorch_version': str(torch.__version__),
        'torchvision_version': str(torchvision.__version__),
        'numpy_version': str(np.__version__),
        'pillow_version': str(PIL.__version__),
        'device': str(device),
        'architecture': ARCHITECTURE,
        'model_module_type': type(model).__name__,
        'output_features': int(model.fc.out_features),
        'classes': list(CLASSES),
        'seed': TRAIN_SEED,
        'epochs': int(args.epochs),
        'batch_size': int(args.batch_size),
        'learning_rate': float(optimizer.param_groups[0]['lr']),
        'optimizer': type(optimizer).__name__,
        'loss': type(criterion).__name__,
        'input_size': list(IMAGE_SIZE),
        'normalization': {'mean': list(IMAGENET_MEAN), 'std': list(IMAGENET_STD)},
        'num_workers': DATALOADER_WORKERS,
        'torch_num_threads': torch.get_num_threads(),
        'determinism_options': {
            'python_seed': TRAIN_SEED,
            'numpy_seed': TRAIN_SEED,
            'pytorch_seed': TRAIN_SEED,
            'python_hash_seed_environment': os.environ.get('PYTHONHASHSEED'),
            'cublas_workspace_config_environment': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        },
        'manifest_path': portable_path(manifest_path),
        'manifest_sha256': sha256_file(manifest_path),
        'pretrained_weights': {
            'used': bool(pretrained_used),
            'enum': PRETRAINED_WEIGHTS.name if pretrained_used else None,
            'url': PRETRAINED_WEIGHTS.url if pretrained_used else None,
            'cache_path': portable_path(weight_path) if pretrained_used and weight_path.is_file() else None,
            'sha256': weight_sha256,
        },
        'max_per_class': args.max_per_class,
        'cache_features': bool(args.cache_features),
    }


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs et batch-size doivent être positifs')
    run_started_at = datetime.now(timezone.utc)
    print('Validation des labels, chemins et empreintes des images...', flush=True)
    try:
        rows, image_hashes = read_labels(args.labels, return_hashes=True)
    except (ValueError, OSError) as error:
        parser.exit(1, f'Entraînement bloqué : {error}\n')
    print(f'Validation réussie : {len(rows)} images.', flush=True)
    torch.manual_seed(TRAIN_SEED)
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.set_num_threads(TORCH_NUM_THREADS)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(pretrained=USE_PRETRAINED_WEIGHTS).to(device)
    selected = {}
    for split in ('train', 'val'):
        selected[split] = [r for r in rows if r['split'] == split]
        if args.max_per_class:
            selected[split] = [r for c in CLASSES for r in random.Random(TRAIN_SEED).sample(
                [x for x in selected[split] if x['label'] == c],
                min(args.max_per_class, sum(x['label'] == c for x in selected[split])))]
    # Le manifeste du checkpoint reflète exactement les images utilisées.
    rows = selected['train'] + selected['val'] + [r for r in rows if r['split'] == 'test']
    loaders = {}
    started = time.monotonic()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.CrossEntropyLoss()
    run_metadata = collect_run_metadata(args, model, optimizer, criterion, device, run_started_at,
                                        pretrained_used=USE_PRETRAINED_WEIGHTS)
    for split in ('train', 'val'):
        dataset = Charts(selected[split])
        if args.cache_features:
            signature = {'rows': selected[split], 'hashes': [image_hashes[r['image']] for r in selected[split]],
                         'transform': {'image_size': list(IMAGE_SIZE), 'mean': list(IMAGENET_MEAN), 'std': list(IMAGENET_STD)},
                         'backbone': ARCHITECTURE, 'pretrained_weights_sha256': run_metadata['pretrained_weights']['sha256'],
                         'torch_version': str(torch.__version__), 'torchvision_version': str(torchvision.__version__)}
            cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
            cache = ROOT / 'results/cv2' / f'features_{split}_{cache_key}.pt'
            if cache.exists():
                saved = torch.load(cache, weights_only=True)
                features, labels = saved['features'], saved['labels']
            else:
                extractor = torch.nn.Sequential(*list(model.children())[:-1]).eval()
                chunks, targets = [], []
                with torch.inference_mode():
                    for index, (images, labels) in enumerate(DataLoader(dataset, batch_size=args.batch_size, num_workers=DATALOADER_WORKERS)):
                        chunks.append(extractor(images.to(device)).flatten(1).cpu())
                        targets.append(labels)
                        if index % 50 == 0:
                            print(f'Features {split}: {min((index+1)*args.batch_size,len(dataset))}/{len(dataset)}', flush=True)
                features, labels = torch.cat(chunks), torch.cat(targets)
                torch.save({'features': features, 'labels': labels}, cache)
            dataset = TensorDataset(features, labels)
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == 'train', num_workers=DATALOADER_WORKERS)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = ROOT / 'results/cv2' / f'train_{stamp}'
    output.mkdir(parents=True)
    checkpoint = ROOT / 'models_cv2' / f'resnet18_{stamp}.pt'
    history, best = [], float('inf')
    for epoch in range(args.epochs):
        record = {'epoch': epoch + 1}
        for split, loader in loaders.items():
            # Backbone et BatchNorm gelés ; seule la tête est entraînée.
            model.eval()
            model.fc.train(split == 'train')
            total_loss, correct, total = 0., 0, 0
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(split == 'train'):
                    logits = model.fc(images) if args.cache_features else model(images)
                    loss = criterion(logits, labels)
                    if split == 'train':
                        loss.backward()
                        optimizer.step()
                total_loss += loss.item() * len(labels)
                correct += (logits.argmax(1) == labels).sum().item()
                total += len(labels)
            record[f'{split}_loss'] = total_loss / total
            record[f'{split}_accuracy'] = correct / total
        history.append(record)
        print(record, flush=True)
        if record['val_loss'] < best:
            best = record['val_loss']
            checkpoint.parent.mkdir(exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'classes': CLASSES, 'trained': True,
                        'epoch': epoch + 1, 'rows': rows, 'image_hashes': {r['image']:image_hashes[r['image']] for r in rows},
                        'pretrained': PRETRAINED_WEIGHTS.name if USE_PRETRAINED_WEIGHTS else None,
                        'run_metadata': run_metadata}, checkpoint)
    (output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    for metric in ('loss', 'accuracy'):
        fig, ax = plt.subplots()
        for split in ('train', 'val'):
            ax.plot([r['epoch'] for r in history], [r[f'{split}_{metric}'] for r in history], label=split)
        ax.set(xlabel='Epoch', ylabel=metric)
        ax.legend()
        fig.savefig(output / f'{metric}.png')
        plt.close(fig)
    summary = {'checkpoint': portable_path(checkpoint), 'epochs': args.epochs, 'device': device,
               'best_validation_loss': best, 'seconds': time.monotonic() - started,
               'counts': {s:sum(r['split']==s for r in rows) for s in ('train','val','test')},
               'cache_features': args.cache_features, 'seed': TRAIN_SEED, 'run_metadata': run_metadata}
    (output / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Checkpoint sélectionné sur validation : {checkpoint}', flush=True)


if __name__ == '__main__':
    main()
