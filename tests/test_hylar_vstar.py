import unittest

from tasks.vstar.reasoning import question, score


class VStarReasoningTests(unittest.TestCase):
    def setUp(self):
        self.doc = {
            "question_id": "0",
            "category": "direct_attributes",
            "label": "D",
            "text": "Question?\n(A) one\n(B) two\nAnswer with the option's letter from the given choices directly.",
        }

    def test_instruction_allows_reasoning_without_direct_answer_demand(self):
        prompt = question(self.doc)
        self.assertNotIn("choices directly", prompt)
        self.assertIn("<think>", prompt)
        self.assertIn("<answer>", prompt)

    def test_declined_answer_does_not_fall_back_to_reasoning(self):
        response = "<think>Options A, B, C and D do not match.</think><answer>Cannot determine.</answer>"
        result = score(self.doc, [response])["vstar_overall_acc"]
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["score"], 0)

    def test_answer_container_takes_precedence(self):
        result = score(self.doc, ["<think>Perhaps A.</think><answer>D</answer>"])[
            "vstar_overall_acc"
        ]
        self.assertEqual(result["prediction"], "D")
        self.assertEqual(result["score"], 1)
