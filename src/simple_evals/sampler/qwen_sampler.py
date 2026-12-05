import threading
from typing import Any

from vllm import LLM, SamplingParams

from ..types import MessageList, SamplerBase, SamplerResponse
from vllm.lora.request import LoRARequest


class QwenSampler(SamplerBase):
    def __init__(
        self,
        model: str = "Qwen/Qwen3-8B",
        adapter_path: str | None = None,
        system_message: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 1024,
        tensor_parallel_size: int = 2,
        gpu_memory_utilization: float = 0.5,
        max_model_len: int | None = None,
        enable_thinking: bool = False,
        max_lora_rank: int = 16,
    ):
        self.system_message = system_message
        self.enable_thinking = enable_thinking
        self._lock = threading.Lock()

        self.adapter_request = (
            LoRARequest("custom_adapter", 1, adapter_path)
            if adapter_path is not None
            else None
        )

        self.llm = LLM(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            enable_lora=adapter_path is not None,
            max_lora_rank=max_lora_rank if adapter_path is not None else None,
        )

        self.sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _pack_message(self, role: str, content: Any) -> dict[str, Any]:
        return {"role": role, "content": content}

    def __call__(self, message_list: MessageList) -> SamplerResponse:
        if self.system_message:
            message_list = [
                self._pack_message("system", self.system_message)
            ] + message_list

        with self._lock:
            outputs = self.llm.chat(
                [message_list],
                sampling_params=self.sampling_params,
                chat_template_kwargs={
                    "enable_thinking": self.enable_thinking
                },
                lora_request=self.adapter_request,
                use_tqdm=False,
            )

        output = outputs[0].outputs[0]

        return SamplerResponse(
            response_text=output.text,
            response_metadata={
                "usage": {
                    "prompt_tokens": len(outputs[0].prompt_token_ids),
                    "completion_tokens": len(output.token_ids),
                }
            },
            actual_queried_message_list=message_list,
        )
