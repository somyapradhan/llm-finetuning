"""Prompt construction and answer extraction for GSM8K."""

import re

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def build_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def normalize_number(s):
    """Parse strings such as '1,234.50', '$12' or '\\text{18}' into a float, else None."""
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not numbers:
        return None
    try:
        return float(numbers[-1])
    except ValueError:
        return None


def last_boxed(text):
    """Content of the last \\boxed{...} (nested braces allowed), or None."""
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
        return None
    return text[start : i - 1]


def last_number(text):
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return normalize_number(numbers[-1]) if numbers else None


def extract_strict(text):
    return normalize_number(last_boxed(text))


def extract_lenient(text):
    boxed = normalize_number(last_boxed(text))
    return boxed if boxed is not None else last_number(text)


def gold_answer(answer_field):
    return normalize_number(answer_field.split("####")[-1])


def is_correct(pred, gold):
    return pred is not None and gold is not None and abs(pred - gold) < 1e-4
