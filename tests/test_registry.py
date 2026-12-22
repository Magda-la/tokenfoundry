import unittest

from tf_registry import index


class Discovery(unittest.TestCase):
    def test_scope(self):
        item = {
            "id": "readOne",
            "path": "/v1/read-one",
            "purpose": "Read one",
            "inputs": {"alias": "name"},
        }
        self.assertEqual(index([item]), {"readOne": "/v1/read-one"})
        for change in (
            {"id": "other"},
            {"path": "/v1/two"},
            {"id": "other", "path": "/v1/../x"},
            {"id": "other", "path": "https://elsewhere"},
        ):
            with self.assertRaises(ValueError):
                index([item, item | change])
