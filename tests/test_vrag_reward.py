import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "VRAG-RL/verl/utils/reward_score/vrag.py"
spec = importlib.util.spec_from_file_location("vrag_reward", path)
reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)


def test_prompt_examples_are_not_model_searches():
    prompt = "<|im_start|>user\nExample: <search>document</search>\n<|im_end|>"
    prediction = prompt + "<answer>Paris</answer>"
    assert reward.compute_format_reward_only(prediction, "Paris", {}) == 0.0
    assert reward.compute_score(prediction, "Paris", {}) == 0.0


def test_valid_trajectory_reaches_answer_scoring():
    prediction = "<search>capital</search><answer>Paris</answer>"
    assert reward.compute_score(prediction, "Paris", {}) == 1.0
    assert reward.compute_score(prediction, "Tokyo", {}) == 0.0
