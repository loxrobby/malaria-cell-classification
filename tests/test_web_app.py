import io
import unittest
from unittest.mock import patch
from PIL import Image
import app as web

def image_bytes():
    out = io.BytesIO()
    Image.new('RGB', (24, 24), (180, 90, 120)).save(out, format='PNG')
    return out.getvalue()

class FakePredictor:
    def predict(self, data):
        return {'prediction':'Parasitized', 'score':0.75, 'threshold':0.35, 'model_version':'test'}

class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()

    def test_missing_image_rejected(self):
        self.assertEqual(self.client.post('/api/predict').status_code, 400)

    def test_invalid_content_rejected(self):
        response = self.client.post('/api/predict', data={'image':(io.BytesIO(b'not an image'), 'sample.png')})
        self.assertEqual(response.status_code, 400)

    def test_valid_image_dispatched_and_returned(self):
        with patch.object(web, 'predictor', return_value=FakePredictor()):
            response = self.client.post('/api/predict', data={'image':(io.BytesIO(image_bytes()), 'cell.png')})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['prediction'], 'Parasitized')
        self.assertEqual(response.json['threshold'], 0.35)

    def test_health_reports_model_unavailable(self):
        with patch.object(web, 'predictor', side_effect=RuntimeError('unavailable')):
            response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 503)

    def test_request_over_limit(self):
        response = self.client.post('/api/predict', data={'image':(io.BytesIO(b'x' * (8 * 1024 * 1024 + 1)), 'big.png')})
        self.assertEqual(response.status_code, 413)

if __name__ == '__main__':
    unittest.main()
