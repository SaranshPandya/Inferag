"""Stands in for OpenRouter: free, instant, and always follows the sources exactly.

It shows how recall works. It says nothing about how reliable a real model is.
"""
import json
import re

import httpx

from demo.scenario import right_answer
from inferag.agents.openrouter_client import OpenRouterClient

MODEL = "simulated/rule-follower"


def _answer(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    sources, case = body["messages"][-1]["content"].split("\n\nCase:\n\n")
    window = re.search(r"refund within (\d+) days", sources)
    # Without a refund rule there is nothing to approve a refund with.
    output = right_answer(json.loads(case), int(window[1]) if window else -1)
    return httpx.Response(200, json={
        "model": body["model"], "provider": "simulated",
        "choices": [{"message": {"content": json.dumps(output)}}],
    })


def simulated_client() -> OpenRouterClient:
    client = OpenRouterClient("simulated", MODEL)
    client.session = httpx.AsyncClient(transport=httpx.MockTransport(_answer))
    return client
