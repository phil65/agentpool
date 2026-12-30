"""Decision models over ACP, as an extension: ``_io.github.phil65/decisions/*``.

A decision model answers typed questions about a state with probabilities and values instead
of prose. ACP has nothing for them. A server with one tells so in
``initialize``: ``agentCapabilities._meta`` has ``io.github.phil65/decisions``. The requests
belong to no session, and nothing of them is in a conversation.

- Request ``_io.github.phil65/decisions/create`` ``{model?, state, questions, ...}``, answered
  with ``{model, answers, usage}``: body and response of OpenRouter's ``POST /decisions``
  (https://openrouter.ai/docs/guides/features/decisions).
- Request ``_io.github.phil65/decisions/models`` ``{}``, answered with ``{models}``; only
  offered (``models`` in the capability) with OpenRouter.

With an OpenRouter model all of this is passed on as it is, so every type of question works
that the model takes. Other backends go through pydantic-ai, which has ``noul``, ``choice``
and ``score``.

``serve-acp`` has one if ``OPENROUTER_API_KEY`` is set (``DEFAULT_MODEL``) or another one is
named (``--decision-model``), unless told not to (``--no-decisions``).

acp-web's ``client.decide()`` is the other side; its README describes the extension.
"""

from dataclasses import asdict
import math
import os
import re
from typing import TYPE_CHECKING, Annotated, Any, Self

from aclientp.exceptions import RequestError
from pydantic import Field, TypeAdapter, ValidationError


if TYPE_CHECKING:
    from pydantic_ai.models.decision import DecisionModel
    from pydantic_ai.providers import Provider


DEFAULT_MODEL = "openrouter-decisions:~typesafe/jev-latest"
"""Asked by ``serve-acp`` if there is an OpenRouter key and no other model is named."""

CAPABILITY = "io.github.phil65/decisions"
CREATE = "_io.github.phil65/decisions/create"
MODELS = "_io.github.phil65/decisions/models"

_JUDGMENTS_ENDPOINT = "/api/v1/decisions"
_VALUES_ENDPOINT = "/api/alpha/extractions"
_NAME_PART = re.compile(r"[A-Za-z0-9@~._:-]+")
_JUDGMENTS = ["noul", "predicate", "choice", "score"]
"""What pydantic-ai can ask (``predicate`` is another name of ``noul``)."""


def create_decider(model: str) -> Decider:
    """What answers with ``model``, pydantic-ai's name of a decision model.

    Raises:
        ValueError: It is no decision model
        ImportError: Its package is missing
        UserError: It has no API key
    """
    prefix, _, name = model.partition(":")
    if not name:
        raise ValueError(f"{model!r} names no model (provider:model)")
    if prefix == "openrouter-decisions":
        return OpenRouterDecider(name)
    return ModelDecider(model)


class Decider:
    """Answers the requests of the extension; as a context manager it closes its connections."""

    capability: dict[str, Any] = {}  # noqa: RUF012
    """What ``initialize`` tells about it."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass

    async def create(self, params: Any) -> dict[str, Any]:
        """Answer the questions of a ``decisions/create`` request.

        Raises:
            RequestError: The parameters are wrong, or the model request failed
        """
        raise NotImplementedError

    async def models(self) -> dict[str, Any]:
        """The models there are."""
        raise RequestError.method_not_found(MODELS)


def _check(params: Any) -> dict[str, Any]:
    """The parameters without ``_meta``, if they have questions."""
    match params:
        case {"model": model} if model is not None and not isinstance(model, str):
            raise RequestError.invalid_params({"details": "`model` must be a string"})
        case {"questions": dict() as questions} if questions:
            return {k: v for k, v in params.items() if k != "_meta"}
    raise RequestError.invalid_params({"details": "`questions` must have at least one question"})


class OpenRouterDecider(Decider):
    """OpenRouter's Decisions API, passed on as it is."""

    capability = {"models": {}}  # noqa: RUF012

    def __init__(self, model: str) -> None:
        if not os.getenv("OPENROUTER_API_KEY"):
            raise ValueError("Decision models of OpenRouter need OPENROUTER_API_KEY")
        self._model = model
        self._provider: Provider[Any] | None = None
        """Made for the first request: most servers are never asked."""

    async def __aexit__(self, *exc: object) -> None:
        provider, self._provider = self._provider, None
        if provider is not None:
            await provider.__aexit__(None, None, None)

    async def _client(self) -> Any:
        from agentpool.llm.inference import openrouter_provider

        if self._provider is None:
            self._provider = provider = openrouter_provider()
            await provider.__aenter__()
        return self._provider.client

    async def _ask(self, method: str, path: str, **options: Any) -> dict[str, Any]:
        from openai import APIError, APIStatusError

        client = await self._client()
        send = client.post if method == "POST" else client.get
        try:
            result = await send(path, cast_to=object, **options)
        except APIStatusError as exc:
            body = exc.body if isinstance(exc.body, dict) else {}
            match body:
                case {"metadata": {"accepted_question_types": list() as accepted}}:
                    data = {"accepted_question_types": accepted}
                case _:
                    data = None
            message = body.get("message") or exc.message
            text = f"Decisions API error ({exc.status_code}): {message}"
            raise RequestError(-32000 - exc.status_code, text, data) from exc
        except (APIError, ValueError) as exc:  # No connection, or no JSON
            raise RequestError.internal_error({"details": f"Decisions API: {exc}"}) from exc
        if not isinstance(result, dict):
            raise RequestError.internal_error({"details": "Decisions API: unexpected response"})
        return result

    async def create(self, params: Any) -> dict[str, Any]:
        body = _check(params)
        body["model"] = body.get("model") or self._model
        result = await self._ask("POST", "/decisions", body=body)
        if not isinstance(result.get("answers"), dict):
            raise RequestError.internal_error({"details": "Decisions API: no answers"})
        return result

    async def models(self) -> dict[str, Any]:
        # The first list lacks chat models that also take value questions
        found: dict[str, dict[str, Any]] = {}
        for query in ({"output_modalities": "decisions"}, {"endpoints": _VALUES_ENDPOINT}):
            result = await self._ask("GET", "/models", options={"params": query})
            entries = result.get("data")
            for entry in entries if isinstance(entries, list) else []:
                if not isinstance(entry, dict) or "id" not in entry:
                    continue
                found.setdefault(entry["id"], _model_info(entry))
        return {"models": list(found.values())}


def _price(value: Any) -> float | None:
    """A price of OpenRouter's list, which has -1 for "it depends"."""
    try:
        price = float(value)
    except TypeError, ValueError:
        return None
    return price if price >= 0 and math.isfinite(price) else None


def _model_info(entry: dict[str, Any]) -> dict[str, Any]:
    """An entry of OpenRouter's model list as the extension has it (acp-web's ``ModelInfo``)."""
    endpoints = entry.get("endpoints") or []
    architecture = entry.get("architecture") or {}
    pricing = entry.get("pricing") or {}
    prices = {k: _price(pricing.get(k)) for k in ("prompt", "completion")}
    info = {
        "id": entry["id"],
        "name": entry.get("name"),
        "description": entry.get("description"),
        "contextLength": entry.get("context_length"),
        "inputModalities": architecture.get("input_modalities"),
        "outputModalities": architecture.get("output_modalities"),
        "pricing": {k: v for k, v in prices.items() if v is not None} or None,
        "endpoints": endpoints,
        "answers": [
            *(["judgments"] if _JUDGMENTS_ENDPOINT in endpoints else []),
            *(["values"] if _VALUES_ENDPOINT in endpoints else []),
        ],
    }
    return {k: v for k, v in info.items() if v is not None}


class ModelDecider(Decider):
    """Any other backend that pydantic-ai has: TypeSafe, OpenAI, Google, Cloudflare, a local one."""

    def __init__(self, model: str) -> None:
        from pydantic_ai.models.decision import DecisionModel

        from agentpool.llm import infer_model

        inferred = infer_model(model)
        if not isinstance(inferred, DecisionModel):
            raise ValueError(f"{model!r} is not a decision model")  # noqa: TRY004
        self._model: DecisionModel[Any] = inferred

    async def __aenter__(self) -> Self:
        await self._model.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._model.__aexit__(None, None, None)

    def _named(self, name: str | None) -> DecisionModel[Any]:
        """The model of a request: the server's, or another one of its provider.

        The name is the client's, which can be any web page: it can end up in a URL
        (Cloudflare), and must not be looked up with ``infer_model``, which also imports
        Python objects. The provider is the server's: a new one would have its own HTTP client.
        """
        if not name or name == self._model.model_name:
            return self._model
        parts = name.split("/")
        if not all(_NAME_PART.fullmatch(part) and part.strip(".") for part in parts):
            raise RequestError.invalid_params({"details": "`model` is no name of a model"})
        if (provider := self._model.provider) is None:
            raise RequestError.invalid_params({"details": "There is no other model"})
        create: Any = type(self._model)
        model: DecisionModel[Any] = create(name, provider=provider)
        return model

    async def create(self, params: Any) -> dict[str, Any]:
        from pydantic_ai.exceptions import AgentRunError, ModelHTTPError, UserError
        from pydantic_ai.models.decision import DecisionQuestion, DecisionRequest

        body = _check(params)
        if unknown := body.keys() - {"model", "state", "questions"}:
            details = f"This backend doesn't take: {', '.join(sorted(unknown))}"
            raise RequestError.invalid_params({"details": details})
        questions = {
            name: {**q, "type": "noul"}
            if isinstance(q, dict) and q.get("type") == "predicate"
            else q
            for name, q in body["questions"].items()
        }
        try:
            question = Annotated[DecisionQuestion, Field(discriminator="type")]
            parsed = TypeAdapter(dict[str, question]).validate_python(questions)
        except ValidationError as exc:
            data = {"details": str(exc), "accepted_question_types": _JUDGMENTS}
            raise RequestError.invalid_params(data) from exc
        try:
            model = self._named(body.get("model"))
            request = DecisionRequest(state=body.get("state", ""), questions=parsed)
            response = await model.decide(request, {})
        except (UserError, ValueError) as exc:
            raise RequestError.invalid_params({"details": str(exc)}) from exc
        except ModelHTTPError as exc:
            raise RequestError(-32000 - exc.status_code, f"Decisions API error: {exc}") from exc
        except AgentRunError as exc:
            raise RequestError.internal_error({"details": str(exc)}) from exc
        usage = response.usage
        cost = {"cost": float(usage.cost)} if usage.cost is not None else {}
        return {
            "model": response.model_name,
            "answers": {name: asdict(answer) for name, answer in response.answers.items()},
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                **cost,
            },
        }
