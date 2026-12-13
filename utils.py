import asyncio
from collections.abc import Callable
import json
from pathlib import Path

from ollama import AsyncClient, Client
from tqdm import tqdm

DEFAULT_MODEL = "qwen3:0.6b"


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
) -> list[str]:
    options = generation_options(temperature, max_tokens, stop)
    responses = []
    with Client(host=host, timeout=300) as client:
        for index, prompt in enumerate(tqdm(prompts, desc="Inference")):
            response = client.chat(
                model=model_name,
                messages=to_messages(prompt),
                options=options,
                stream=False,
                think=think,
            )
            output = response.message.content or ""
            responses.append(output)
            if on_response is not None:
                on_response(index, output)
    return responses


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
