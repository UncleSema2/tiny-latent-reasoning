import unittest

from tasks.hrbench.reasoning import question, score


class HRBenchReasoningTests(unittest.TestCase):
    def test_uses_reasoning_prompt_and_scores_only_final_answer(self):
        doc = {
            "question": "Which?",
            "A": "first",
            "B": "second",
            "answer": "B",
            "index": 1,
            "category": "single",
            "cycle_category": "example",
        }
        self.assertIn("<think>", question(doc))
        self.assertEqual(
            score(doc, ["<think>A</think><answer>B</answer>"])["average"]["gpt_score"],
            1,
        )
        self.assertEqual(
            score(doc, ["<think>B</think><answer>I cannot tell</answer>"])["average"][
                "gpt_score"
            ],
            0,
        )


if __name__ == "__main__":
    unittest.main()
