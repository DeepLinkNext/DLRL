"""Thread-safe terminal reward for the integer-answer DAPO dataset."""
import re

BOX = re.compile(r"\\boxed\s*\{([^{}]*)\}")
INTEGER = re.compile(r"[+-]?[0-9]{1,32}")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    final = solution_str.rsplit("</think>", 1)[-1]
    answers = BOX.findall(final)
    if not answers:
        return 0.0
    answer = answers[-1].strip()
    if not INTEGER.fullmatch(answer):
        return 0.0
    return float(int(answer) == int(ground_truth))
