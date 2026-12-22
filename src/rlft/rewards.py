"""Training rewards."""

from rlft.answers import extract_strict, is_correct, last_boxed

FORMAT_BONUS = 0.1


def _correct(response, gold):
    return 1.0 if is_correct(extract_strict(response), gold) else 0.0


def _correct_with_format_bonus(response, gold):
    reward = _correct(response, gold)
    if last_boxed(response) is not None:
        reward += FORMAT_BONUS
    return reward


REWARDS = {
    "correct": _correct,
    "correct_format": _correct_with_format_bonus,
}
REWARD_MODES = tuple(REWARDS)


def compute_reward(response, gold, mode="correct"):
    return REWARDS[mode](response, gold)
