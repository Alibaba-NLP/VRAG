import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vrag_agent.generation import LLMGenerationManager


class ObservationImageTest(unittest.TestCase):
    def test_empty_or_exhausted_search_does_not_reuse_another_rows_image(self):
        processor = Mock(merge_size=1, return_value={"image_grid_thw": torch.tensor([[1, 1, 1]])})
        manager = SimpleNamespace(
            processor=SimpleNamespace(image_processor=processor, image_token="<image>"),
            tokenizer=Mock(return_value={"input_ids": torch.ones(2, 1)}),
            retrievaled_images=[[], ["seen.png"]],
        )
        results = [[{"image_file": "new.png"}], [{"image_file": "seen.png"}]]
        with patch("vrag_agent.generation.process_image", side_effect=lambda path, *_: path):
            _, prompts, data, inputs = LLMGenerationManager._process_next_obs(manager, results, None)

        self.assertEqual([row["image"] for row in data], [["new.png"], []])
        self.assertEqual(manager.retrievaled_images, [["new.png"], ["seen.png"]])
        self.assertEqual(len(inputs), 2)
        self.assertIn("<image>", prompts[0])
        for prompt in prompts[1:]:
            self.assertNotIn("<image>", prompt)
            self.assertIn("No new images", prompt)

    def test_empty_result_is_a_text_observation(self):
        manager = SimpleNamespace(
            processor=SimpleNamespace(image_processor=Mock(merge_size=1)),
            tokenizer=Mock(return_value={"input_ids": torch.ones(1, 1)}),
            retrievaled_images=[[]],
        )
        _, prompts, data, _ = LLMGenerationManager._process_next_obs(manager, [[]], None)
        self.assertEqual(data, [{"image": []}])
        self.assertIn("No new images", prompts[0])
