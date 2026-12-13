"""Opt-in integration tests: RUN_OLLAMA_SMOKE=1 python -m unittest discover -s tests -v."""

import os
import unittest

from ollama import Client

import evaluate
from experiments import answer
import utils


@unittest.skipUnless(os.environ.get("RUN_OLLAMA_SMOKE") == "1", "requires a running Ollama server")
class OllamaSmokeTests(unittest.TestCase):
    model = os.environ.get("OLLAMA_MODEL", utils.DEFAULT_MODEL)

    def test_connection_and_model_available(self):
        with Client(timeout=30) as client:
            models = client.list().models
        self.assertIn(self.model, [model.model for model in models])

    def test_generate_response(self):
        outputs = utils.inference(
            self.model,
            [[{"type": "human", "content": "What is the capital of France? Answer briefly."}]],
            temperature=0,
            max_tokens=64,
        )
        self.assertEqual(len(outputs), 1)
        self.assertTrue(outputs[0].strip(), "Ollama returned an empty answer")

    def test_judge_sample_answers_returns_labels(self):
        sample = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]["base"]
        for sample_answer in (sample["correct_answer"], sample["incorrect_answer"]):
            with self.subTest(answer=sample_answer):
                label = answer.judge_answer(
                    sample["question"], sample_answer, sample["correct_answer"], self.model,
                )
                self.assertIn(label, ("CORRECT", "INCORRECT"))


if __name__ == "__main__":
    unittest.main()
