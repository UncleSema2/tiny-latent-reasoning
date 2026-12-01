"""Rule-first and API-based correctness judging for HyLaR RL."""

import re
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from methods.hylar.depo import outcome_reward, response_text

# The released HyLaR judge instruction is retained for comparable rewards.
SYSTEM_PROMPT = (
    "You are a strict and objective answer judge. Your sole task is to determine if the model's predicted answer matches the ground-truth answer based on the question provided.\n"
    "Important Rules:\n"
    "1. **Absolute Truth**: The Ground Truth Answer is the ONLY standard. Even if you think it is factually incorrect, you must judge based on it. Do not introduce your own knowledge.\n"
    "2. **Multiple Choice**: If the ground truth is an option (e.g., 'A' or 'A. Text'), the prediction is correct if it contains the same option letter OR the exact content of that option.\n"
    "3. **Numeric/Format**: Ignore case, punctuation, and minor formatting differences. Numeric values must be equivalent (e.g., 1.0 = 1).\n"
    "4. **Key Information**: If the ground truth is a long sentence or phrase, the prediction is correct if it captures the essential key information required by the question and ground truth.\n"
    "Output only 'yes' or 'no'."
)


def _strip_instruction(question):
    for instruction in (
        "Put the letter of your choice within \\boxed{}.",
        "Put your final answer within \\boxed{}.",
        "Given the answer in a single word and put it within \\boxed{}.",
    ):
        question = question.replace(instruction, "")
    return question.strip()


def judge(
    questions,
    responses,
    answers,
    *,
    grade_answer,
    client,
    model="gpt-5",
    fallback_model="gpt-6.1-sol",
    workers=32,
    state=None,
):
    """Apply the author's rule grader, then judge unresolved responses by API.

    ``grade_answer`` is the released mathruler grader; ``client`` is an OpenAI
    client. An explicitly missing model uses the configured fallback; other
    API failures propagate rather than silently changing correctness.
    Returns correctness scores and records suitable for checkpointing the judge.
    Reuse ``state`` across batches to retain and checkpoint the fallback choice.
    """
    if not (len(questions) == len(responses) == len(answers)) or workers < 1:
        raise ValueError("Invalid judge batch or worker count")
    predictions = [response_text(response) for response in responses]
    result, records = [], []
    pending = []
    state = {} if state is None else state
    active_model = [state.setdefault("active_model", model)]
    if active_model[0] not in {model, fallback_model}:
        raise ValueError("Judge state is incompatible with configured models")
    lock = threading.Lock()
    for i, (prediction, answer) in enumerate(zip(predictions, answers, strict=True)):
        match = re.search(r"<answer>(.*?)</answer>", prediction, re.DOTALL)
        extracted = match.group(1).strip() if match else "None"
        correct = bool(grade_answer(extracted, answer))
        result.append(float(correct))
        records.append({"method": "rule", "extracted": extracted})
        if not correct and prediction.strip() and answer is not None:
            pending.append(i)

    def request(index):
        question = _strip_instruction(questions[index] or "")
        prompt = (
            f"Question: {question}\n"
            f"Ground Truth Answer: {answers[index]}\n"
            f"Predicted Answer: {predictions[index]}\n"
            "Judge: Does the predicted answer match the ground truth? Reply 'yes' or 'no'."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        with lock:
            selected = active_model[0]
        try:
            response = client.chat.completions.create(
                model=selected, messages=messages, max_completion_tokens=8000
            )
        except Exception as error:
            if (
                selected != model
                or not fallback_model
                or fallback_model == model
                or getattr(error, "code", None)
                not in {"model_not_found", "model_decommissioned"}
            ):
                raise
            with lock:
                active_model[0] = fallback_model
                state["active_model"] = fallback_model
            selected = fallback_model
            response = client.chat.completions.create(
                model=selected, messages=messages, max_completion_tokens=8000
            )
        text = response.choices[0].message.content
        if not text:
            raise ValueError("Judge returned an empty response")
        text = text.strip().lower()
        return float("yes" in text and "no" not in text), {
            "method": "api",
            "requested_model": selected,
            "fallback": selected != model,
            "model": getattr(response, "model", None),
            "response_id": getattr(response, "id", None),
            "reply": text,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (value, record) in zip(
            pending, pool.map(request, pending), strict=True
        ):
            result[index], records[index] = value, record
    return result, records


def score_rollouts(
    rows,
    response_ids,
    response_mask,
    tokenizer,
    *,
    grade_answer,
    client,
    state=None,
    model="gpt-5",
    fallback_model="gpt-6.1-sol",
    workers=32,
    reference_lengths=None,
):
    """Judge grouped responses and calculate the released outcome rewards.

    The published training path never updates its length-history service; its
    absent history yields zero reference lengths and disables length penalties.
    Callers can supply explicit per-prompt history when reproducing another run.
    Returned judge records retain the actual model and response identifiers.
    """
    if (
        not rows
        or response_ids.ndim != 2
        or response_mask.shape != response_ids.shape
        or not response_ids.shape[1]
        or response_ids.shape[0] % len(rows)
    ):
        raise ValueError("Responses must form nonempty groups for all prompts")
    group_size = response_ids.shape[0] // len(rows)
    if group_size < 2:
        raise ValueError("Each prompt needs at least two responses")
    mask = response_mask.bool()
    if not mask[:, 0].all() or (mask[:, 1:] > mask[:, :-1]).any():
        raise ValueError("Response masks must be nonempty and right padded")
    if reference_lengths is None:
        reference_lengths = [0] * len(rows)
    if len(reference_lengths) != len(rows) or any(x < 0 for x in reference_lengths):
        raise ValueError("Invalid reference lengths")
    lengths = mask.sum(dim=1).tolist()
    texts = [
        tokenizer.decode(tokens[:length].tolist(), skip_special_tokens=False)
        for tokens, length in zip(response_ids, lengths, strict=True)
    ]
    questions = [row["question"] for row in rows for _ in range(group_size)]
    answers = [row["answer"] for row in rows for _ in range(group_size)]
    correctness, records = judge(
        questions,
        texts,
        answers,
        grade_answer=grade_answer,
        client=client,
        state=state,
        model=model,
        fallback_model=fallback_model,
        workers=workers,
    )
    scores = [
        outcome_reward(text, correct, length, reference_lengths[i // group_size])
        for i, (text, correct, length) in enumerate(
            zip(texts, correctness, lengths, strict=True)
        )
    ]
    rewards = torch.tensor([score["overall"] for score in scores]).reshape(
        -1, group_size
    )
    accuracy = torch.tensor([score["accuracy"] for score in scores]).reshape(
        -1, group_size
    )
    grouped_texts = [
        texts[i : i + group_size] for i in range(0, len(texts), group_size)
    ]
    return rewards, accuracy, grouped_texts, records
