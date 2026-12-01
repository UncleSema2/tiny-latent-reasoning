"""Reasoning prompt and final-answer scoring for MMVP."""

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.tasks.mmvp.utils import mmvp_doc_to_text, mmvp_process_results


def question(doc, lmms_eval_specific_kwargs=None):
    return (
        mmvp_doc_to_text(doc) + "\nReason about the image inside <think></think> tags, "
        "then give the option letter inside <answer></answer> tags."
    )


def score(doc, results):
    answer = extract_final_mcq_answer(results[0] if results else "", list("AB"))
    return mmvp_process_results(doc, [answer or ""])
