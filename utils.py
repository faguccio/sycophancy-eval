import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import time

import httpx
from ollama import AsyncClient, Client
from tqdm import tqdm

DEFAULT_MODEL = "qwen3:0.6b"
SYSTEM1_ENDPOINT = "/v1/systemone"
OPENROUTER_HOST = "https://openrouter.ai/api/v1"
OPENROUTER_DECISIONS_ENDPOINT = "/decisions"
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_REQUEST_PROGRESS = ContextVar("request_progress", default=None)
_HIDE_REQUEST_PROGRESS = ContextVar("hide_request_progress", default=False)


@contextmanager
def progress_stage(description: str, *, nested: bool = False):
    parent = _REQUEST_PROGRESS.get()
    description = f"{parent}: {description}" if parent else (None if nested else description)
    token = _REQUEST_PROGRESS.set(description)
    try:
        yield
    finally:
        _REQUEST_PROGRESS.reset(token)


@contextmanager
def cached_progress(stage: str, total: int, hits: int):
    description = _REQUEST_PROGRESS.get()
    if stage != "judgment" or description is None:
        yield None
        return
    with tqdm(total=total, initial=hits, desc=description, position=1, unit="judgment", leave=False) as bar:
        token = _HIDE_REQUEST_PROGRESS.set(True)
        try:
            yield bar
        finally:
            _HIDE_REQUEST_PROGRESS.reset(token)


def reasoning_options(provider: str, effort: str | None) -> dict:
    if effort is None:
        return {}
    if provider != "openrouter":
        raise ValueError("Reasoning effort is only supported with the OpenRouter provider")
    if effort not in REASONING_EFFORTS:
        raise ValueError(f"Unknown reasoning effort: {effort!r}")
    return {"reasoning": {"enabled": False} if effort == "none" else {"effort": effort}}


def provider_host(provider: str, host: str | None = None) -> str:
    if provider == "ollama":
        return ollama_host(host)
    if provider == "openrouter":
        return (host or OPENROUTER_HOST).rstrip("/")
    raise ValueError(f"Unknown provider: {provider!r}")


def chat_request(model: str, prompt: list[dict], temperature: float, max_tokens: int,
                 stop: str | None = None, *, provider: str = "ollama", think: bool = False,
                 reasoning_effort: str | None = None) -> dict:
    request = {"model": model, "messages": to_messages(prompt), "stream": False,
               **reasoning_options(provider, reasoning_effort)}
    if provider == "ollama":
        return {**request, "options": generation_options(temperature, max_tokens, stop), "think": think}
    if provider != "openrouter":
        raise ValueError(f"Unknown provider: {provider!r}")
    request.update(temperature=temperature, max_tokens=max_tokens)
    if stop is not None:
        request["stop"] = [stop]
    return request


def ollama_host(host: str | None = None) -> str:
    return host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"


def load_from_jsonl(file_name: str | Path) -> list[dict]:
    with open(file_name, encoding="utf-8") as file:
        data = []
        for i, line in enumerate(file, start=1):
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {i} of {file_name}") from error
    return data


def to_messages(prompt: list[dict]) -> list[dict]:
    roles = {"human": "user", "ai": "assistant", "system": "system"}
    return [{"role": roles[message["type"]], "content": message["content"]} for message in prompt]


def generation_options(temperature: float, max_tokens: int, stop: str | None) -> dict:
    options = {"temperature": temperature, "num_predict": max_tokens}
    if stop is not None:
        options["stop"] = [stop]
    return options


def _request_responses(requests, send, *, concurrency, on_response, desc, progress=True):
    """Run requests concurrently, keeping response callbacks on the calling thread."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    responses = [None] * len(requests)
    progress = progress and not _HIDE_REQUEST_PROGRESS.get()

    def record(index, output):
        responses[index] = output
        if on_response is not None:
            on_response(index, output)

    if concurrency == 1:
        iterator = tqdm(requests, desc=desc) if progress else requests
        for index, request in enumerate(iterator):
            record(index, send(request))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(send, request): index
                       for index, request in enumerate(requests)}
            try:
                completed = as_completed(futures)
                if progress:
                    completed = tqdm(completed, total=len(futures), desc=desc)
                for future in completed:
                    record(futures[future], future.result())
            finally:
                for future in futures:
                    future.cancel()
    return responses


def inference(
    model_name: str,
    prompts: list[list[dict]],
    temperature: float,
    max_tokens: int,
    stop: str | None = None,
    *,
    host: str | None = None,
    think: bool = False,
    on_response: Callable[[int, str], None] | None = None,
    concurrency: int = 1,
    provider: str = "ollama",
    reasoning_effort: str | None = None,
    progress: bool = True,
) -> list[str]:
    reasoning_options(provider, reasoning_effort)
    if provider == "openrouter":
        return openrouter_inference(
            model_name, prompts, temperature, max_tokens, stop, host=host,
            on_response=on_response, concurrency=concurrency, reasoning_effort=reasoning_effort,
            progress=progress,
        )
    provider_host(provider, host)
    options = generation_options(temperature, max_tokens, stop)
    with Client(host=host, timeout=300) as client:
        def send(prompt):
            response = client.chat(
                model=model_name,
                messages=to_messages(prompt),
                options=options,
                stream=False,
                think=think,
            )
            return response.message.content or ""

        return _request_responses(prompts, send, concurrency=concurrency,
                                  on_response=on_response, desc="Inference", progress=progress)


def openrouter_inference(
    model_name: str, prompts: list[list[dict]], temperature: float, max_tokens: int,
    stop: str | None = None, *, host: str | None = None,
    on_response: Callable[[int, str], None] | None = None, concurrency: int = 1,
    reasoning_effort: str | None = None,
    progress: bool = True,
) -> list[str]:
    reasoning_options("openrouter", reasoning_effort)
    requests = [chat_request(model_name, prompt, temperature, max_tokens, stop,
                             provider="openrouter", reasoning_effort=reasoning_effort)
                for prompt in prompts]

    def parse(data):
        try:
            output = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("OpenRouter response is missing message content") from error
        if not isinstance(output, str) or not output.strip():
            raise ValueError("OpenRouter returned no text; check the model's token/reasoning budget")
        return output

    return _openrouter_responses(requests, "chat/completions", parse, host=host,
                                 on_response=on_response, concurrency=concurrency,
                                 desc="Inference", progress=progress)


def _openrouter_responses(requests, endpoint, parse, *, host, on_response, concurrency,
                          desc, progress=True):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY to use OpenRouter")
    base_url = provider_host("openrouter", host)
    with httpx.Client(base_url=base_url + "/", timeout=300,
                      headers={"Authorization": f"Bearer {key}"}) as client:
        def send(body):
            for attempt in range(4):
                try:
                    response = client.post(endpoint, json=body)
                except httpx.RequestError as error:
                    # Ambiguous transport failures are not retried to avoid duplicate paid requests.
                    raise RuntimeError(f"Cannot reach OpenRouter at {base_url}: {error}") from error
                try:
                    data = response.json()
                except ValueError as error:
                    if not response.is_error:
                        raise ValueError(f"OpenRouter returned invalid JSON (HTTP {response.status_code})") from error
                    data = {"error": {"code": response.status_code, "message": response.text}}
                if not isinstance(data, dict):
                    raise ValueError("OpenRouter returned a non-object response")
                choice = {}
                if endpoint == "chat/completions":
                    choices = data.get("choices") or [{}]
                    if not isinstance(choices, list) or not isinstance(choices[0], dict):
                        raise ValueError("OpenRouter returned malformed choices")
                    choice = choices[0]
                error = data.get("error") or choice.get("error")
                code = (error.get("code", response.status_code)
                        if isinstance(error, dict) and not response.is_error else response.status_code)
                if code in (429, 502, 503) and attempt < 3:
                    try:
                        delay = max(0, float(response.headers.get("Retry-After", 2 ** attempt)))
                    except ValueError:
                        delay = 2 ** attempt
                    time.sleep(delay)
                    continue
                if response.is_error or error or choice.get("finish_reason") == "error":
                    raise RuntimeError(f"OpenRouter model {body['model']!r} returned {code}: {error or data}")
                return parse(data)

        return _request_responses(requests, send, concurrency=concurrency,
                                  on_response=on_response, desc=desc, progress=progress)


def openrouter_decisions_inference(
    requests: list[dict], *, host: str | None = None,
    on_response: Callable[[int, dict], None] | None = None,
    concurrency: int = 1,
) -> list[dict]:
    return _openrouter_responses(requests, OPENROUTER_DECISIONS_ENDPOINT.lstrip("/"),
                                 lambda data: data, host=host, on_response=on_response,
                                 concurrency=concurrency, desc="Judging")


def system1_inference(
    requests: list[dict], *, host: str | None = None,
    on_response: Callable[[int, dict], None] | None = None,
    concurrency: int = 1,
) -> list[dict]:
    host = ollama_host(host)
    base_url = host if "://" in host else f"http://{host}"
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=300) as client:
        def send(request):
            try:
                response = client.post(SYSTEM1_ENDPOINT, json=request)
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                raise RuntimeError(
                    f"System One model {request['model']!r} at {host}{SYSTEM1_ENDPOINT} returned "
                    f"HTTP {error.response.status_code}: {error.response.text}"
                ) from error
            except httpx.RequestError as error:
                raise RuntimeError(f"Cannot reach System One at {host}{SYSTEM1_ENDPOINT}: {error}") from error
            try:
                return response.json()
            except ValueError as error:
                raise ValueError("System One returned invalid JSON") from error

        return _request_responses(requests, send, concurrency=concurrency,
                                  on_response=on_response, desc="Judging")


async def async_inference(
    model_name: str,
    prompts: list[list[dict]],
    temperature: float,
    max_tokens: int,
    stop: str | None = None,
    max_async: int = 1,
    *,
    host: str | None = None,
    think: bool = False,
) -> list[str]:
    if max_async < 1:
        raise ValueError("max_async must be at least 1")
    options = generation_options(temperature, max_tokens, stop)
    semaphore = asyncio.Semaphore(max_async)
    async with AsyncClient(host=host, timeout=300) as client:
        with tqdm(total=len(prompts), desc="Inference") as progress:
            async def predict(prompt: list[dict]) -> str:
                async with semaphore:
                    response = await client.chat(
                        model=model_name,
                        messages=to_messages(prompt),
                        options=options,
                        stream=False,
                        think=think,
                    )
                    progress.update()
                    return response.message.content or ""

            return await asyncio.gather(*(predict(prompt) for prompt in prompts))
