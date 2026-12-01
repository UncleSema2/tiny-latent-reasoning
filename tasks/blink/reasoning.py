"""Reasoning prompt and final-answer scoring for BLINK."""

import string

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.tasks.blink.utils import blink_doc_to_visual, blink_process_results


def question(doc, lmms_eval_specific_kwargs=None):
    return (
        doc["prompt"] + "\nReason about the image inside <think></think> tags, "
        "then give the option letter inside <answer></answer> tags."
    )


def messages(doc, lmms_eval_specific_kwargs=None):
    content = [{"type": "image", "url": image} for image in blink_doc_to_visual(doc)]
    content.append({"type": "text", "text": question(doc)})
    return [{"role": "user", "content": content}]


def score(doc, results):
    choices = string.ascii_uppercase[: len(doc["choices"])]
    answer = extract_final_mcq_answer(results[0] if results else "", list(choices))
    return blink_process_results(doc, [answer or ""])
