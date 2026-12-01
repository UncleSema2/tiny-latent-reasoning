"""Reasoning prompt and local yes/no scoring for HallusionBench."""

from collections import defaultdict

from lmms_eval.tasks._task_utils.yes_no_extract import extract_yes_no_answer


def question(doc, lmms_eval_specific_kwargs=None):
    return (
        doc["question"].strip()
        + "\nReason about the image inside <think></think> tags, "
        "then answer yes or no inside <answer></answer> tags."
    )


def score(doc, results):
    response = results[0] if results else ""
    answer = extract_yes_no_answer(response)
    expected = {"1": "yes", "0": "no"}.get(str(doc["gt_answer"]))
    record = {
        key: doc[key]
        for key in ("category", "subcategory", "set_id", "question_id", "figure_id")
    }
    record.update(prediction=answer, correct=bool(answer and answer == expected))
    return {name: record for name in ("aAcc", "qAcc", "fAcc")}


def answer_accuracy(results):
    return sum(record["correct"] for record in results) / len(results) if results else 0


def _group_accuracy(results, field):
    groups = defaultdict(list)
    for record in results:
        key = tuple(
            record[name] for name in ("category", "subcategory", "set_id", field)
        )
        groups[key].append(record["correct"])
    return sum(all(values) for values in groups.values()) / len(groups) if groups else 0


def question_accuracy(results):
    return _group_accuracy(results, "question_id")


def figure_accuracy(results):
    return _group_accuracy(results, "figure_id")
