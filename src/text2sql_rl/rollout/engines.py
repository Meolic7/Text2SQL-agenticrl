"""vLLM-backed GenerateFn (used by eval, SFT data synthesis, and the GRPO adapter)."""

from __future__ import annotations

from text2sql_rl.rollout.agent_loop import ChatFormatter, GenOutput, GenRequest


class VLLMEngine:
    def __init__(self, llm, formatter: ChatFormatter, temperature: float = 0.0, top_p: float = 1.0,
                 want_logprobs: bool = False, lora_request=None, seed: int | None = None):
        self.llm = llm
        self.fmt = formatter
        self.temperature = temperature
        self.top_p = top_p
        self.want_logprobs = want_logprobs
        self.lora_request = lora_request
        self.seed = seed

    def __call__(self, requests: list[GenRequest]) -> list[GenOutput]:
        from vllm import SamplingParams

        prompts, params = [], []
        for r in requests:
            ids = r.token_ids if r.token_ids is not None else self.fmt.encode(self.fmt.render(r.messages, True))
            prompts.append({"prompt_token_ids": ids})
            params.append(SamplingParams(
                temperature=self.temperature, top_p=self.top_p, max_tokens=max(1, r.max_tokens),
                logprobs=0 if self.want_logprobs else None, seed=self.seed,
            ))
        kwargs = {"use_tqdm": False}
        if self.lora_request is not None:
            kwargs["lora_request"] = self.lora_request
        outs = self.llm.generate(prompts, params, **kwargs)
        results = []
        for o in outs:
            c = o.outputs[0]
            lps = None
            if self.want_logprobs and c.logprobs is not None:
                lps = [step[tok].logprob for step, tok in zip(c.logprobs, c.token_ids, strict=True)]
            results.append(GenOutput(text=c.text, token_ids=list(c.token_ids), logprobs=lps,
                                     finish_reason=c.finish_reason or "stop"))
        return results


def build_llm(model: str, max_model_len: int = 8192, gpu_memory_utilization: float = 0.85,
              enable_lora: bool = False, max_lora_rank: int = 64, dtype: str = "bfloat16", seed: int = 0):
    from vllm import LLM

    return LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
               enable_lora=enable_lora, max_lora_rank=max_lora_rank, dtype=dtype, seed=seed,
               enable_prefix_caching=True)
