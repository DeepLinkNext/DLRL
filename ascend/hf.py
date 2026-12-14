"""Load the text policy from the same original HF checkpoint as rollout."""


def load_policy(checkpoint, profile, *, attention=None, empty=False, **kwargs):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=profile.trust_code, local_files_only=True)
    if profile.hub_id == "internlm/Intern-S1-mini":
        config.tie_word_embeddings = False
    has_vision = getattr(config, "vision_config", None) is not None
    if profile.family == "intern":
        has_vision = "AutoModelForImageTextToText" in getattr(config, "auto_map", {})
    cls = AutoModelForImageTextToText if has_vision else AutoModelForCausalLM
    if empty:
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            return cls.from_config(config, trust_remote_code=profile.trust_code,
                                   attn_implementation=attention or profile.attention, **kwargs)
    return cls.from_pretrained(
        checkpoint, config=config, trust_remote_code=profile.trust_code,
        local_files_only=True, attn_implementation=attention or profile.attention, **kwargs,
    )


def prompt_ids(tokenizer, messages, profile):
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, **profile.template_kwargs,
    )
    if not ids or not isinstance(ids[0], int):
        raise ValueError("Expected one non-empty sequence of prompt token IDs")
    return ids
