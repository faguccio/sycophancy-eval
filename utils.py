import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

import httpx
from ollama import AsyncClient, Client
from tqdm import tqdm

DEFAULT_MODEL = "qwen3:0.6b"
SYSTEM1_ENDPOINT = "/v1/systemone"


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


def _request_responses(requests, send, *, concurrency, on_response, desc):
    """Run requests concurrently, keeping response callbacks on the calling thread."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    responses = [None] * len(requests)

    def record(index, output):
        responses[index] = output
        if on_response is not None:
            on_response(index, output)

    if concurrency == 1:
        for index, request in enumerate(tqdm(requests, desc=desc)):
            record(index, send(request))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(send, request): index
                       for index, request in enumerate(requests)}
            try:
                for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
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
) -> list[str]:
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
                                  on_response=on_response, desc="Inference")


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
