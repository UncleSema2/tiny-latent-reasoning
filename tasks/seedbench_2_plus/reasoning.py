"""Reasoning prompt and final-answer scoring for SEED-Bench-2-Plus."""

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.tasks.seedbench_2_plus.utils import seed_doc_to_text, seed_process_result


def question(doc, lmms_eval_specific_kwargs=None):
    return seed_doc_to_text(
        doc,
        {
            "img_token": "<image>",
            "post_prompt": "Reason about the image inside <think></think> tags, "
            "then give the option letter inside <answer></answer> tags.",
        },
    )


def score(doc, results):
    answer = extract_final_mcq_answer(results[0] if results else "", list("ABCD"))
    return seed_process_result(doc, [answer or ""])
