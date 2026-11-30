"""Original routing with Qwen default-only three-head majority voting."""
from aimo_research.submission_inference import are_robust as _original_are_robust

def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    if not problems:
        return []
    if model_id == "allenai/Olmo-3-7B-Think" and reasoning_effort == "default":
        from aimo_research.olmo_submission import are_robust as predict_olmo
        return predict_olmo(problems)
    if model_id == "Qwen/Qwen3.5-4B" and reasoning_effort == "default":
        from aimo_research.qwen_vote_submission import are_robust as predict
        return predict(problems)
    if model_id == "Skywork/Skywork-OR1-Math-7B" and reasoning_effort == "default":
        from skywork_f27_delta64 import predict
        return predict(problems)
    return _original_are_robust(model_id, reasoning_effort, problems)
