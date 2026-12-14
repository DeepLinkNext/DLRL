"""DLRL model identity and initial accelerator execution settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    hub_id: str
    architectures: tuple[str, ...]
    layers: tuple[str, ...]
    family: str
    tp: int = 1
    trust_code: bool = False
    attention: str = "sdpa"
    response_tokens: int = 16384

    @property
    def template_kwargs(self):
        if self.family == "gpt-oss":
            return {"reasoning_effort": "medium"}
        return {"enable_thinking": True}


MODELS = {
    "qwen3-0.6b": Model(
        "Qwen/Qwen3-0.6B", ("Qwen3ForCausalLM",),
        ("Qwen3DecoderLayer",), "qwen",
    ),
    "qwen3-4b": Model(
        "Qwen/Qwen3-4B", ("Qwen3ForCausalLM",),
        ("Qwen3DecoderLayer",), "qwen",
    ),
    "qwen35-4b": Model(
        "Qwen/Qwen3.5-4B", ("Qwen3_5ForConditionalGeneration",),
        ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"), "qwen",
    ),
    "intern-s1-mini": Model(
        "internlm/Intern-S1-mini", ("InternS1ForConditionalGeneration",),
        ("Qwen3DecoderLayer", "InternS1VisionLayer"), "intern", trust_code=True,
    ),
    "intern-s2-preview": Model(
        "internlm/Intern-S2-Preview", ("InternS2PreviewForConditionalGeneration",),
        ("InternS2PreviewDecoderLayer",), "intern", tp=2, trust_code=True, attention="eager",
    ),
    "glm47-flash": Model(
        "zai-org/GLM-4.7-Flash", ("Glm4MoeLiteForCausalLM",),
        ("Glm4MoeLiteDecoderLayer",), "glm", tp=2,
    ),
    "gemma4-e2b-it": Model(
        "google/gemma-4-E2B-it", ("Gemma4ForConditionalGeneration",),
        ("Gemma4TextDecoderLayer",), "gemma", response_tokens=2048,
    ),
    "gpt-oss-20b": Model(
        "openai/gpt-oss-20b", ("GptOssForCausalLM",),
        ("GptOssDecoderLayer",), "gpt-oss", tp=2, attention="eager",
    ),
}


@dataclass(frozen=True)
class Hardware:
    rollout_memory: float
    max_num_seqs: int
    offload: bool
    device: str = "npu"


HARDWARE = {
    "910B2": Hardware(0.45, 64, True),
    "910C": Hardware(0.55, 128, False),
    "BW1000": Hardware(0.42, 64, True, "cuda"),
}
ALGORITHMS = {
    "grpo": "grpo",
    "reinforce++": "reinforce_plus_plus_baseline",
    "dapo": "grpo",
    "dpo": None,
}
