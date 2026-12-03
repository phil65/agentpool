"""pydantic-ai model helpers: model inference, callables as models, a fixed-args test model."""

from agentpool.llm.function_model import function_to_model
from agentpool.llm.inference import infer_model
from agentpool.llm.test_model import FixedArgsTestModel

__all__ = ["FixedArgsTestModel", "function_to_model", "infer_model"]
