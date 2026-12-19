"""MMMU helpers that ask for, and score, a final "Answer: X" line."""

import re

from lmms_eval.tasks.mmmu.utils import (  # noqa: F401  (re-exported for mmmu_val_ans.yaml)
    mmmu_aggregate_results,
    mmmu_doc_to_messages,
    mmmu_doc_to_text,
    mmmu_doc_to_visual,
    mmmu_process_results,
)

INSTRUCTION = '\n\nEnd your response with a final line of the form "Answer: X".'
ANSWER_LINE = re.compile(r"Answer\s*[:：]\s*(.+)")


def extract_answer(text: str) -> str:
    matches = ANSWER_LINE.findall(text or "")
    return matches[-1].strip().strip("*").strip() if matches else (text or "")


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return mmmu_doc_to_text(doc, lmms_eval_specific_kwargs) + INSTRUCTION


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    messages = mmmu_doc_to_messages(doc, lmms_eval_specific_kwargs)
    for part in reversed(messages[-1]["content"]):
        if part.get("type") == "text":
            part["text"] += INSTRUCTION
            break
    return messages


def process_results(doc, results):
    return mmmu_process_results(doc, [extract_answer(results[0])])
