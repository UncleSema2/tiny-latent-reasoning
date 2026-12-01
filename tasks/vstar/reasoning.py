"""Reasoning prompt for the HyLaR V* evaluation."""

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer


def question(doc, lmms_eval_specific_kwargs=None):
    suffix = "\nAnswer with the option's letter from the given choices directly."
    text = doc["text"].removesuffix(suffix)
    return (
        text + "\nReason about the image inside <think></think> tags, "
        "then give the option letter inside <answer></answer> tags."
    )


def score(doc, results):
    response = results[0] if results else ""
    predicted = extract_final_mcq_answer(response, list("ABCD")) or None
    target = doc["label"].strip().upper()
    result = {
        "question_id": doc["question_id"],
        "category": doc.get("category", "unknown"),
        "score": float(predicted == target),
        "prediction": predicted,
        "ground_truth": target,
    }
    return {f"vstar_{result['category']}_acc": result, "vstar_overall_acc": result}
