"""Decision models over ACP, as an extension: ``_io.github.phil65/decisions/*``.

A decision model answers typed questions about a state with probabilities and values instead
of prose. ACP has nothing for them. A server with one (``--decision-model``) tells so in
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

acp-web's ``client.decide()`` is the other side; its README describes the extension.
"""

from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated, Any

from aclientp.exceptions import RequestError
from pydantic import Field, TypeAdapter, ValidationError


if TYPE_CHECKING:
    from pydantic_ai.models import Model
    from pydantic_ai.models.decision import DecisionModel


CAPABILITY = "io.github.phil65/decisions"
CREATE = "_io.github.phil65/decisions/create"
MODELS = "_io.github.phil65/decisions/models"

_JUDGMENTS_ENDPOINT = "/api/v1/decisions"
_VALUES_ENDPOINT = "/api/alpha/extractions"
_JUDGMENTS = ["noul", "predicate", "choice", "score"]
"""What pydantic-ai can ask (``predicate`` is another name of ``noul``)."""


def create_decider(model: str) -> Decider:
    """What answers with ``model``, pydantic-ai's name of a decision model.

    Raises:
        ValueError: It is no decision model
        UserError: It has no API key
    """
    prefix, _, name = model.partition(":")
    if prefix == "openrouter-decisions" and name:
        return OpenRouterDecider(name)
    return ModelDecider(model)


class Decider:
    """Answers the requests of the extension."""

    capability: dict[str, Any] = {}  # noqa: RUF012
    """What ``initialize`` tells about it."""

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
        from agentpool.llm.inference import openrouter_provider

        self._model = model
        self._client = openrouter_provider().client

    async def _ask(self, method: str, path: str, **options: Any) -> dict[str, Any]:
        from openai import APIConnectionError, APIStatusError

        send = self._client.post if method == "POST" else self._client.get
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
        except APIConnectionError as exc:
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
            for entry in result.get("data") or []:
                found.setdefault(entry["id"], _model_info(entry))
        return {"models": list(found.values())}


def _model_info(entry: dict[str, Any]) -> dict[str, Any]:
    """An entry of OpenRouter's model list as the extension has it (acp-web's ``ModelInfo``)."""
    endpoints = entry.get("endpoints") or []
    architecture = entry.get("architecture") or {}
    pricing = entry.get("pricing") or {}
    prices = {k: float(pricing[k]) for k in ("prompt", "completion") if k in pricing}
    info = {
        "id": entry["id"],
        "name": entry.get("name"),
        "description": entry.get("description"),
        "contextLength": entry.get("context_length"),
        "inputModalities": architecture.get("input_modalities"),
        "outputModalities": architecture.get("output_modalities"),
        "pricing": {k: v for k, v in prices.items() if v >= 0} or None,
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
        from agentpool.llm import infer_model

        self._prefix = model.partition(":")[0]
        self._model = self._checked(infer_model(model))

    @staticmethod
    def _checked(model: Model[Any]) -> DecisionModel[Any]:
        from pydantic_ai.models.decision import DecisionModel

        if not isinstance(model, DecisionModel):
            raise ValueError(f"{model.model_name!r} is not a decision model")  # noqa: TRY004
        return model

    def _named(self, name: str) -> DecisionModel[Any]:
        """Another model of the same provider.

        The name is the client's, so not with agentpool's ``infer_model``: that one also
        imports Python objects (``import:``), and takes several names.
        """
        from pydantic_ai.models import infer_model

        return self._checked(infer_model(f"{self._prefix}:{name}"))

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
            name = body.get("model")
            model = self._named(name) if name else self._model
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
