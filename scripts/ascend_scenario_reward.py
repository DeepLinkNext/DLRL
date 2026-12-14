async def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    if data_source == "taco":
        from taco_reward import check_answer

        return float(await check_answer("train", ground_truth, solution_str))
    if data_source == "math":
        from math_reference.deepscaler import get_deepscaler_rule_based_reward

        return float(get_deepscaler_rule_based_reward(solution_str, ground_truth))
    raise ValueError(f"Unexpected scenario data source: {data_source}")
