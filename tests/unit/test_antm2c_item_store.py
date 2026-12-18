import unittest

from mmctr.data.datasets.antm2c import build_item_index


class AntM2CItemStoreTests(unittest.TestCase):
    def test_first_appearance_mapping_is_stable_and_contiguous(self):
        index = build_item_index([9, 4, 9, 7])
        self.assertEqual((1, 2, 1, 3), index.encode_many([9, 4, 9, 7]))
        self.assertEqual(3, index.item_count)


if __name__ == "__main__":
    unittest.main()
