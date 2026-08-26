"""Shared local LLM (Qwen2.5-0.5B-Instruct via transformers, CPU).

One cached instance is shared by every agent node to keep memory flat.
"""
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

from src.config import LLM_MODEL


@lru_cache(maxsize=1)
def get_chat() -> ChatHuggingFace:
    pipe = HuggingFacePipeline.from_model_id(
        model_id=LLM_MODEL,
        task="text-generation",
        pipeline_kwargs={
            # 220 cut the last bullet off mid-sentence; 320 lets answers finish
            "max_new_tokens": 320,
            "do_sample": False,
            "return_full_text": False,
        },
    )
    return ChatHuggingFace(llm=pipe)


def generate(system: str, user: str) -> str:
    """Single grounded completion. Small local models drift; callers must
    treat the output as untrusted and validate/fallback accordingly."""
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    return get_chat().invoke(messages).content.strip()
