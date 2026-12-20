import os
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel, CLIPProcessor


class ClipEmbeddingsTest(unittest.TestCase):
    def test_image_and_text_embeddings_match_projected_model_output(self):
        config = CLIPConfig(
            text_config={
                "vocab_size": 16,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 8,
                "bos_token_id": 1,
                "eos_token_id": 2,
            },
            vision_config={
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 8,
                "patch_size": 4,
            },
            projection_dim=4,
        )
        torch.manual_seed(1)
        model = CLIPModel(config).eval()
        pixels = torch.ones(1, 3, 8, 8)
        tokens = torch.tensor([[1, 2]])

        class Processor:
            def __call__(self, *, images=None, text=None, **kwargs):
                if images is not None:
                    return {"pixel_values": pixels}
                return {"input_ids": tokens}

        with torch.no_grad():
            output = model(input_ids=tokens, pixel_values=pixels)
            expected_image = torch.nn.functional.normalize(output.image_embeds, dim=-1)[0]
            expected_text = torch.nn.functional.normalize(output.text_embeds, dim=-1)[0]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGB", (8, 8)).save(path)
            with patch.dict(os.environ, {"DATABASE_URL": "unused", "UPLOAD_DIR": directory}):
                from app.ingestion import embedders

            with (
                patch.object(CLIPModel, "from_pretrained", return_value=model),
                patch.object(CLIPProcessor, "from_pretrained", return_value=Processor()),
            ):
                embedders._load_clip.cache_clear()
                try:
                    image_features = model.get_image_features
                    text_features = model.get_text_features

                    def as_tensor(result):
                        return result if isinstance(result, torch.Tensor) else result.pooler_output

                    for legacy in (False, True):
                        with self.subTest(legacy=legacy), ExitStack() as stack:
                            if legacy:
                                stack.enter_context(patch.object(
                                    model, "get_image_features",
                                    side_effect=lambda **kwargs: as_tensor(image_features(**kwargs)),
                                ))
                                stack.enter_context(patch.object(
                                    model, "get_text_features",
                                    side_effect=lambda **kwargs: as_tensor(text_features(**kwargs)),
                                ))
                            image = embedders.embed_image_clip(str(path))
                            text = embedders.embed_text_clip("example")
                            torch.testing.assert_close(torch.tensor(image), expected_image)
                            torch.testing.assert_close(torch.tensor(text), expected_text)
                finally:
                    embedders._load_clip.cache_clear()


if __name__ == "__main__":
    unittest.main()
