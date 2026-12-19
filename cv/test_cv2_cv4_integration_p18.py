"""Tests ciblés P1.8 : intégration CV2/CV4 sans écriture dans les résultats."""
from pathlib import Path
import hashlib
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_data_extractor as cv4
from chart_classifier import (CLASSES, ROOT, load_checkpoint, load_image,
                              portable_path, predict_chart, resolve_checkpoint_path,
                              validate_classification, validate_probabilities)
from ocr_extraction import OCRExtractor


class FixedModel:
    def __init__(self, output):
        self.output = output
        self.calls = 0

    def __call__(self, batch):
        self.calls += 1
        return self.output


class IntegrationP18Tests(unittest.TestCase):
    def test_historical_checkpoint_loads_from_foreign_working_directory(self):
        checkpoint = ROOT / 'models_cv2/resnet18_20261117_010609_069660.pt'
        digest_before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        sample = ROOT / 'ChartQA Dataset/test/png/00339007006077.png'
        with tempfile.TemporaryDirectory(prefix='chart2data_p18_cwd_') as foreign_cwd:
            previous = Path.cwd()
            try:
                os.chdir(foreign_cwd)
                model, metadata = load_checkpoint('models_cv2/resnet18_20261117_010609_069660.pt')
                self.assertFalse(model.training)
                self.assertEqual(metadata['classes'], CLASSES)
                with torch.inference_mode():
                    label, probabilities = predict_chart(model, load_image(sample).unsqueeze(0), metadata['classes'])
            finally:
                os.chdir(previous)
        self.assertIn(label, CLASSES)
        self.assertEqual(list(probabilities), CLASSES)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        self.assertEqual(portable_path(resolve_checkpoint_path(checkpoint)),
                         'models_cv2/resnet18_20261117_010609_069660.pt')
        self.assertEqual(digest_before, hashlib.sha256(checkpoint.read_bytes()).hexdigest())

    def test_probability_and_shape_validation(self):
        valid = torch.tensor([[.1, .2, .3, .4]])
        validate_probabilities(valid)
        with self.assertRaises(ValueError):
            predict_chart(FixedModel(torch.zeros(1, 3)), torch.zeros(1, 3, 224, 224))
        with self.assertRaises(ValueError):
            predict_chart(FixedModel(torch.zeros(2, 4)), torch.zeros(1, 3, 224, 224))
        for invalid in (torch.tensor([[float('nan'), 0., 0., 1.]]),
                        torch.tensor([[float('inf'), 0., 0., 1.]]),
                        torch.tensor([[-.1, .2, .3, .6]]),
                        torch.tensor([[.1, .2, .3, .3]])):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_probabilities(invalid)
        for invalid_logits in (torch.tensor([[float('nan'), 0., 0., 1.]]),
                               torch.tensor([[float('inf'), 0., 0., 1.]])):
            with self.assertRaises(ValueError):
                predict_chart(FixedModel(invalid_logits), torch.zeros(1, 3, 224, 224))

    def test_cv4_runs_one_forward_and_reuses_same_classification_for_ocr(self):
        model = FixedModel(torch.tensor([[9., 0., 0., 0.]]))
        metadata = {'classes': list(CLASSES)}
        observed = {}
        with tempfile.TemporaryDirectory(prefix='chart2data_p18_') as temporary:
            image_path = Path(temporary) / 'chart.png'
            Image.new('RGB', (80, 60), 'white').save(image_path)

            def fake_ocr(_extractor, path, variants=('original', 'clahe'), annotation=None,
                         classification=None):
                observed['classification'] = classification
                return {'texts': [], 'errors': [], 'uncertainties': []}, None

            with patch.object(cv4, 'load_checkpoint', return_value=(model, metadata)), \
                    patch.object(cv4, 'create_reader', return_value=object()), \
                    patch.object(cv4, 'cached_texts', return_value=(None, None)), \
                    patch.object(OCRExtractor, 'extract', fake_ocr), \
                    patch.object(cv4, 'extract_bars', return_value={
                        'rows': [], 'bars': [], 'errors': [], 'uncertainties': [], 'calibration': None}):
                extractor = cv4.ChartDataExtractor(checkpoint='models_cv2/fake.pt')
                result, _ = extractor.extract(image_path)

        self.assertEqual(model.calls, 1)
        self.assertEqual(observed['classification']['chart_type'], 'v_bar')
        self.assertEqual(observed['classification']['probabilities'], result['chart_probabilities'])
        self.assertEqual(result['checkpoint'], 'models_cv2/fake.pt')

    def test_ocr_classifier_path_and_legacy_call_signature(self):
        class EmptyReader:
            def readtext(self, *_args, **_kwargs):
                return []

        model = FixedModel(torch.tensor([[0., 0., 8., 0.]]))
        extractor = OCRExtractor(reader=EmptyReader(), checkpoint=None)
        extractor.classifier, extractor.classes = model, list(CLASSES)
        with tempfile.TemporaryDirectory(prefix='chart2data_p18_ocr_') as temporary:
            image = Path(temporary) / 'gray.png'
            Image.new('L', (80, 60), 255).save(image)
            # Signature historique avec annotation en troisième position.
            result, _ = extractor.extract(image, ('original',), None)
        self.assertEqual(model.calls, 1)
        self.assertEqual(result['chart_type'], 'line')
        self.assertEqual(list(result['chart_probabilities']), CLASSES)

    def test_reused_classification_must_be_valid_and_match_predicted_class(self):
        valid = dict(chart_type='pie', probabilities=dict(zip(CLASSES, [.1, .1, .1, .7])))
        self.assertEqual(validate_classification(valid)[0], 'pie')
        invalid = dict(chart_type='v_bar', probabilities=dict(zip(CLASSES, [.1, .1, .1, .7])))
        with self.assertRaises(ValueError):
            validate_classification(invalid)
        nan_case = dict(chart_type='v_bar', probabilities=dict(zip(CLASSES, [float('nan'), 0., 0., 1.])))
        with self.assertRaises(ValueError):
            validate_classification(nan_case)


if __name__ == '__main__':
    unittest.main()
