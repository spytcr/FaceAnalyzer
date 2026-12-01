import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from app.routers.cameras import CameraCreate, build_stream_url


class CameraValidationTests(unittest.TestCase):
    def test_rejects_empty_name_and_unknown_type(self):
        with self.assertRaises(ValidationError):
            CameraCreate(name="   ", url="0", type="unknown")

    def test_rtsp_credentials_are_url_encoded(self):
        camera = SimpleNamespace(
            type="rtsp",
            url="rtsp://camera.local/live",
            username="user@example.com",
            password="p@ss/word",
        )
        self.assertEqual(
            build_stream_url(camera),
            "rtsp://user%40example.com:p%40ss%2Fword@camera.local/live",
        )


if __name__ == "__main__":
    unittest.main()
