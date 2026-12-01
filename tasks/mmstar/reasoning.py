"""Reasoning prompt and final-answer scoring for MMStar."""

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.tasks.mmstar.utils import mmstar_process_results


def question(doc, lmms_eval_specific_kwargs=None):
    return (
        doc["question"].strip()
        + "\nReason about the image inside <think></think> tags, "
        "then give the option letter inside <answer></answer> tags."
    )


def score(doc, results):
    answer = extract_final_mcq_answer(results[0] if results else "", list("ABCD"))
    return mmstar_process_results(doc, [answer or ""])
