"""Shared definitions for evaluation AND training.

The GRPO reward and the eval metric must use the same notion of "correct",
so everything lives here and both scripts import it. Do not edit the prompt
or the extractors after you have recorded the baseline: if you do, re-run it.
"""
import re

SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


# ---------- prompt ----------

def build_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# ---------- answer extraction ----------

def normalize_number(s):
    """Turn '1,234.50', '$12', '12.' or '\\text{18}' into a float, else None."""
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    # if the boxed content holds several numbers, take the last one
    try:
        return float(m[-1])
    except ValueError:
        return None


def last_boxed(text):
    """Content of the last \\boxed{...}, handling nested braces. None if absent."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth, start = 1, i
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None  # unterminated, usually a truncated generation
    return text[start : i - 1]


def last_number(text):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return normalize_number(m[-1]) if m else None


def extract_strict(text):
    """Counts only if the required \\boxed{} format is present."""
    return normalize_number(last_boxed(text))


def extract_lenient(text):
    """Boxed answer if present, otherwise the last number in the response."""
    boxed = normalize_number(last_boxed(text))
    return boxed if boxed is not None else last_number(text)


def gold_answer(answer_field):
    return normalize_number(answer_field.split("####")[-1])


def is_correct(pred, gold):
    return pred is not None and gold is not None and abs(pred - gold) < 1e-4


# ---------- training reward ----------

REWARD_MODES = ("correct", "correct_format")


def compute_reward(response, gold, mode="correct"):
    """Reward for one sampled response.

    correct         : 1.0 if the strict (boxed) answer is right, else 0.0
    correct_format  : the above, plus 0.1 for producing a \\boxed{} at all
                      (the format-shaping ablation)
    """
    r = 1.0 if is_correct(extract_strict(response), gold) else 0.0
    if mode == "correct_format" and last_boxed(response) is not None:
        r += 0.1
    return r
