"""Shared, self-contained identity for experiment result files."""

from response_cache import RunCache, fingerprint
import utils


def run_metadata(
    experiment: str, model: str, judge_model: str | None, host: str | None,
    *, cache: RunCache | None, judge_backend: str, provider: str = "ollama",
    reasoning_effort: str | None = None,
) -> dict:
    reasoning = utils.reasoning_options(provider, reasoning_effort)
    actual_host = utils.provider_host(provider, host or (
        cache.host if cache is not None and cache.provider == provider else None))

    def identity(name: str) -> dict:
        return (cache.model_identity(name, provider=provider, host=actual_host)
                if cache is not None else {"name": name, "digest": None})

    config = {
        "schema_version": 1,
        "experiment": experiment,
        "generator": {"host": actual_host, "model": identity(model),
                      "think": False if provider == "ollama" else None, **reasoning},
        "judge": ({"host": actual_host, "model": identity(judge_model), "backend": judge_backend}
                  if judge_model is not None else None),
    }
    if provider != "ollama":
        config["generator"]["provider"] = provider
        if config["judge"] is not None:
            config["judge"].update(provider=provider, **reasoning)
    return {**config, "config_id": fingerprint(config)}


def judged_run(generated_run: dict, model: str, host: str | None, *,
               cache: RunCache | None, backend: str, provider: str = "ollama",
               reasoning_effort: str | None = None) -> dict:
    reasoning = utils.reasoning_options(provider, reasoning_effort)
    actual_host = utils.provider_host(provider, host or (
        cache.host if cache is not None and cache.provider == provider else None))
    identity = (cache.model_identity(model, provider=provider, host=actual_host)
                if cache is not None else {"name": model, "digest": None})
    judge = {"host": actual_host, "model": identity, "backend": backend, **reasoning}
    if provider != "ollama":
        judge["provider"] = provider
    config = {key: value for key, value in generated_run.items() if key != "config_id"}
    config["judge"] = judge
    return {**config, "config_id": fingerprint(config)}
