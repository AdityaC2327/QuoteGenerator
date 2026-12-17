import unittest
from unittest.mock import patch

import torch

import generate


class FakeTokenizer:
    eos_token = "<eos>"
    eos_token_id = 0

    def encode(self, text, return_tensors):
        self.encoded_text = text
        self.return_tensors = return_tensors
        return torch.tensor([[1, 2]])

    def decode(self, tokens, skip_special_tokens):
        return "Generate a happy quote: Keep moving."


class FakeModel:
    def generate(self, input_ids, **kwargs):
        self.input_ids = input_ids
        self.kwargs = kwargs
        return input_ids


class GenerateQuoteTests(unittest.TestCase):
    def test_returns_generated_text_without_prompt(self):
        model = FakeModel()
        tokenizer = FakeTokenizer()

        result = generate.generate_quote("happy", model=model, tokenizer=tokenizer)

        self.assertEqual(result, "Keep moving.")
        self.assertEqual(tokenizer.encoded_text, "Generate a happy quote: ")
        self.assertTrue(torch.equal(model.kwargs["attention_mask"], torch.ones((1, 2), dtype=torch.long)))
        self.assertEqual(model.kwargs["pad_token_id"], tokenizer.eos_token_id)

    def test_loads_model_and_tokenizer_on_demand(self):
        model = object()
        tokenizer = FakeTokenizer()
        with patch.object(generate.GPT2LMHeadModel, "from_pretrained", return_value=model) as load_model, \
             patch.object(generate.AutoTokenizer, "from_pretrained", return_value=tokenizer) as load_tokenizer:
            loaded_model, loaded_tokenizer = generate.load_generator("local-model")

        self.assertIs(loaded_model, model)
        self.assertIs(loaded_tokenizer, tokenizer)
        self.assertEqual(tokenizer.pad_token, tokenizer.eos_token)
        load_model.assert_called_once_with("local-model")
        load_tokenizer.assert_called_once_with("local-model")


if __name__ == "__main__":
    unittest.main()
