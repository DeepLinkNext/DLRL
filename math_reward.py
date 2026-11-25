"""Shared math correctness rule for verl and post-training evaluation."""
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

EXTRACTION = [LatexExtractionConfig(), ExprExtractionConfig()]


def score(answer, response):
    final = response.rsplit("</think>", 1)[-1]
    gold = parse(str(answer), extraction_config=EXTRACTION)
    prediction = parse(final, extraction_config=EXTRACTION)
    return bool(verify(gold, prediction))


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return float(score(ground_truth, solution_str))
