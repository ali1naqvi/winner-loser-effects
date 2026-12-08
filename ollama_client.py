import json
import urllib.request


def ask_ollama(url, model, system_prompt, user_prompt, temperature, seed, timeout, conversation=None,
               *, num_predict=32):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            *(conversation or []),
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)
