import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from methods.hylar.judge import judge, score_rollouts


class JudgeTests(unittest.TestCase):
    def test_grouped_scoring_uses_masked_responses_and_rule_then_judge(self):
        class Tokenizer:
            def decode(self, tokens, *, skip_special_tokens):
                assert len(tokens) == 1 and not skip_special_tokens
                answer = "A" if tokens[0] == 1 else "B"
                return (
                    "<think>x</think><|canvas_start|><|canvas|><|canvas_end|>"
                    f"<think>y</think><answer>{answer}</answer>"
                )

        response = SimpleNamespace(
            id="id",
            model="gpt-5",
            choices=[SimpleNamespace(message=SimpleNamespace(content="no"))],
        )
        create = Mock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        rewards, accuracy, texts, records = score_rollouts(
            [{"question": "q", "answer": "A"}],
            torch.tensor([[1, 0], [2, 0]]),
            torch.tensor([[1, 0], [1, 0]]),
            Tokenizer(),
            grade_answer=lambda prediction, answer: prediction == answer,
            client=client,
            workers=1,
        )
        torch.testing.assert_close(rewards, torch.tensor([[1.0, 0.1]]))
        self.assertEqual(accuracy.tolist(), [[1.0, 0.0]])
        self.assertEqual(len(texts[0]), 2)
        self.assertEqual([record["method"] for record in records], ["rule", "api"])
        self.assertEqual(create.call_count, 1)

    def test_missing_model_uses_and_records_authorized_fallback(self):
        class MissingModel(Exception):
            code = "model_not_found"

        response = SimpleNamespace(
            id="reply-id",
            model="replacement-snapshot",
            choices=[SimpleNamespace(message=SimpleNamespace(content="yes"))],
        )
        create = Mock(side_effect=[MissingModel(), response, response])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        state = {}
        scores, records = judge(
            ["q"],
            ["<answer>two</answer>"],
            ["2"],
            grade_answer=lambda *_: False,
            client=client,
            fallback_model="replacement",
            workers=1,
            state=state,
        )
        self.assertEqual(scores, [1.0])
        self.assertTrue(records[0]["fallback"])
        self.assertEqual(records[0]["model"], "replacement-snapshot")
        judge(
            ["q"],
            ["<answer>two</answer>"],
            ["2"],
            grade_answer=lambda *_: False,
            client=client,
            fallback_model="replacement",
            workers=1,
            state=state,
        )
        self.assertEqual(
            [x.kwargs["model"] for x in create.call_args_list],
            ["gpt-5", "replacement", "replacement"],
        )
        self.assertEqual(state["active_model"], "replacement")

    def test_only_unresolved_answers_are_sent_to_the_api(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="yes"))]
        )
        create = Mock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        predictions = [
            "<answer>A</answer>",
            "<|canvas_start|><|canvas|><|canvas_end|><answer>two</answer><|im_end|>",
        ]
        scores, records = judge(
            ["q1", "q2 Put your final answer within \\boxed{}."],
            predictions,
            ["A", "2"],
            grade_answer=lambda prediction, answer: prediction == answer,
            client=client,
        )
        self.assertEqual(scores, [1.0, 1.0])
        self.assertEqual([x["method"] for x in records], ["rule", "api"])
        self.assertEqual(create.call_count, 1)
        kwargs = create.call_args.kwargs
        self.assertNotIn("temperature", kwargs)
        prompt = kwargs["messages"][1]["content"]
        self.assertIn("<|canvas_start|><canvas><|canvas_end|>", prompt)
        self.assertNotIn("<|im_end|>", prompt)
        self.assertNotIn("\\boxed{}", prompt)


if __name__ == "__main__":
    unittest.main()
