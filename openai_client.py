import json
import os
import urllib.error
import urllib.request


def ask_openai(url, model, system_prompt, user_prompt, temperature, seed, timeout,
               conversation=None, *, num_predict=128):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            *(conversation or []),
            {"role": "user", "content": user_prompt},
        ],
        "reasoning_effort": "none",
        "temperature": temperature,
        "max_completion_tokens": num_predict,
        "service_tier": "default",
        "store": False,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        request_id = error.headers.get("x-request-id", "unavailable")
        raise RuntimeError(
            f"OpenAI request failed with HTTP {error.code} (request ID {request_id})"
        ) from None
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop" or not choice["message"]["content"]:
        raise ValueError(f"Incomplete OpenAI decision (finish reason {choice['finish_reason']})")
    return {"message": choice["message"], "usage": result["usage"], "model": result["model"]}
