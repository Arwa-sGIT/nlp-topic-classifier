import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import build  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.texts = [
            "goal hockey puck ice rink goal hockey",
            "hockey player scored a goal on the ice",
            "rocket orbit satellite space rocket launch",
            "space telescope orbit planet rocket satellite",
        ] * 3
        self.labels = [0, 0, 1, 1] * 3

    def test_pipeline_learns_separable_topics(self):
        pipe = build(LogisticRegression(max_iter=1000, C=10))
        pipe.fit(self.texts, self.labels)
        self.assertEqual(list(pipe.predict(self.texts)), self.labels)

    def test_tfidf_vocabulary_excludes_stop_words(self):
        pipe = build(LogisticRegression(max_iter=1000, C=10))
        pipe.fit(self.texts, self.labels)
        vocab = pipe.named_steps["tfidf"].vocabulary_
        self.assertIn("hockey", vocab)
        self.assertNotIn("the", vocab)


if __name__ == "__main__":
    unittest.main()
