"""The support agent. It read the policy once and never noticed that it changed."""
import asyncio
from typing import Tuple

from demo.scenario import ACTIONS, OLD_DAYS, POLICY_START, SOURCE, cases, policy
from demo.simulated_model import simulated_client
from inferag.agents.openrouter_client import OpenRouterClient
from inferag.recall.replay import build_prompt
from inferag.recall.service import RecallService
from inferag.settings import DATABASE_URL, OPENROUTER_API_KEY, OPENROUTER_MODEL
from inferag.storage.recall_store import RecallStore

OWNER = "demo"


def create_service(live: bool) -> Tuple[RecallService, str]:
    if not DATABASE_URL:
        raise SystemExit("Set DATABASE_URL first, see the README.")
    if live and not (OPENROUTER_API_KEY and OPENROUTER_MODEL):
        raise SystemExit("--live needs OPENROUTER_API_KEY and OPENROUTER_MODEL.")
    client = OpenRouterClient() if live else simulated_client()
    return RecallService(client, RecallStore(DATABASE_URL)), client.model


async def clear(store: RecallStore) -> None:
    """Delete what earlier demos stored. Other owners' data isn't touched."""
    async with store._connect() as db:
        for table in ("recalls", "decisions", "passage_changes", "passages",
                      "source_versions", "sources"):
            await db.execute(f"DELETE FROM inferag.{table} WHERE owner_id = %s", (OWNER,))


async def run_agent(service: RecallService) -> int:
    """Decide every case with the old policy, and log the decisions."""
    await clear(service.store)
    version = await service.add_version(OWNER, SOURCE, policy(OLD_DAYS), POLICY_START)
    parallel = asyncio.Semaphore(20)

    async def decide(case):
        topic, instructions, schema = ACTIONS[case["action"]]
        evidence = [p for p in version["passages"] if p["heading"] == topic]
        async with parallel:
            result = await service.llm_client.decide(
                service.llm_client.model, instructions,
                build_prompt(case["input"], evidence), schema,
            )
        return {
            "external_id": case["id"], "agent": "support-agent", "action": case["action"],
            "subject": case["input"]["item"], "model": service.llm_client.model,
            "instructions": instructions, "input": case["input"], "output_schema": schema,
            "output": result["output"], "compare_fields": list(schema["properties"]),
            "evidence": [p["id"] for p in evidence],
            "occurred_at": case["occurred_at"], "as_of": None,
        }

    decisions = await asyncio.gather(*(decide(case) for case in cases()))
    results = await service.log_decisions(OWNER, decisions)
    failed = [r for r in results if r["status"] != "created"]
    if failed:
        raise RuntimeError(f"{len(failed)} decisions weren't logged, such as {failed[0]}")
    return len(results)
