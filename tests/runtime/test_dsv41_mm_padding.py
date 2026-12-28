import unittest
from array import array

import torch

from hcu_sglang.models.deepseek.current_v4.execution.mm_padding import pad_mm_tokens
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs


class TestMultimodalPadding(unittest.TestCase):
    def test_image_offsets_and_distinct_pad_values(self):
        tokens = array("q", [5, 9, 9, 8, 9, 9, 4])
        original = tokens[:]
        items = [
            MultimodalDataItem(modality=Modality.IMAGE, feature=torch.zeros(1, 3), offsets=[(1, 2), (4, 4)]),
            MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(1, 3), offsets=[(5, 5)]),
        ]
        for item in items:
            item.set_pad_value()
        first, second = (item.pad_value for item in items)
        self.assertNotEqual(first, second)
        padded = pad_mm_tokens(tokens, MultimodalInputs(mm_items=items, im_token_id=9))
        self.assertEqual(padded, array("q", [5, first, first, 8, first, second, 4]))
        self.assertEqual(tokens, original)

    def test_no_items(self):
        ids = array("q", [5])
        self.assertEqual(pad_mm_tokens(ids, MultimodalInputs(mm_items=[])), ids)

    def test_no_tokens(self):
        ids = array("q")
        image = MultimodalDataItem(modality=Modality.IMAGE, pad_value=101, offsets=[])
        self.assertEqual(pad_mm_tokens(ids, MultimodalInputs(mm_items=[image], im_token_id=9)), ids)


if __name__ == "__main__":
    unittest.main()
