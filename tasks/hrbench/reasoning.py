"""Reasoning prompt and strict answer extraction for HRBench."""

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.tasks.hrbench.utils import hrbench_doc_to_options


def question(doc, lmms_eval_specific_kwargs=None):
    options = hrbench_doc_to_options(doc)
    choices = "\n".join(f"{key}. {value}" for key, value in options.items())
    return (
        f"{doc['question'].strip()}\n{choices}\n"
        "Reason about the image inside <think></think> tags, "
        "then give the option letter inside <answer></answer> tags."
    )


def score(doc, results):
    options = hrbench_doc_to_options(doc)
    prediction = extract_final_mcq_answer(results[0] if results else "", list(options))
    record = {
        "index": doc["index"],
        "cycle_category": doc["cycle_category"],
        "gpt_score": int(prediction == doc["answer"].strip().upper()),
    }
    return {doc["category"]: record, "average": record}
