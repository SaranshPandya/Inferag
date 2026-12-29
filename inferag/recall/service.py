import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List

from inferag.agents.openrouter_client import OpenRouterClient
from inferag.recall.passages import split_passages, text_hash
from inferag.recall.replay import check_output, classify, replay, swap_evidence
from inferag.storage.recall_store import RecallStore

logger = logging.getLogger(__name__)

MAX_PARALLEL_CALLS = 30
# Below the 5 minute lease, so an item is finished before anyone else can claim it.
ITEM_TIMEOUT = 240


class RecallService:
    """Finds past decisions that relied on an outdated source, and rechecks them."""

    def __init__(self, llm_client: OpenRouterClient, store: RecallStore):
        self.llm_client = llm_client
        self.store = store

    async def add_version(self, owner_id: str, key: str, content: str,
                          effective_from) -> Dict[str, Any]:
        passages = split_passages(content)
        if not passages:
            raise ValueError("The source has no text")
        return await self.store.add_version(
            owner_id, key, text_hash(content), effective_from, passages
        )

    async def log_decisions(self, owner_id: str,
                            decisions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = []
        for decision in decisions:
            result = {"external_id": decision["external_id"]}
            try:
                missing = set(decision["compare_fields"]) - set(decision["output"])
                if missing:
                    raise ValueError(f"compare_fields not in output: {', '.join(sorted(missing))}")
                check_output(decision["output_schema"], decision["output"])
                request_hash = hashlib.sha256(
                    json.dumps(decision, sort_keys=True, default=str).encode()
                ).hexdigest()
                result.update(await self.store.log_decision(owner_id, decision, request_hash))
            except ValueError as e:
                result.update(status="invalid", error=str(e))
            results.append(result)
        return results

    async def replay_items(self, owner_id: str, recall_id: int, limit: int,
                           include_possible: bool) -> Dict[str, int]:
        """Replay the next few items. Call again until none remain."""
        token, items = await self.store.claim(owner_id, recall_id, limit, include_possible)
        parallel = asyncio.Semaphore(MAX_PARALLEL_CALLS)
        await asyncio.gather(*(
            self._replay_item(owner_id, recall_id, decision_id, token, parallel)
            for decision_id in items
        ))
        return {
            "processed": len(items),
            "remaining": await self.store.remaining(owner_id, recall_id, include_possible),
        }

    async def _replay_item(self, owner_id, recall_id, decision_id, token, parallel):
        item = await self.store.get_replay(owner_id, recall_id, decision_id)
        if item is None:  # the decision was deleted meanwhile
            return
        decision = item["decision"]
        try:
            corrected = swap_evidence(
                decision["evidence"], item["source_id"],
                item["governing_version_id"], item["changes"],
            )
            async with asyncio.timeout(ITEM_TIMEOUT):
                runs = await replay(
                    self.llm_client, decision, corrected, item["runs"], parallel
                )
        except Exception as e:
            logger.warning("Replaying decision %s failed: %s", decision_id, type(e).__name__)
            await self.store.fail(
                owner_id, recall_id, decision_id, token, str(e) or type(e).__name__
            )
            return
        status, new_output = classify(
            decision["output"],
            [r["output"] for r in runs if r["arm"] == "old"],
            [r["output"] for r in runs if r["arm"] == "new"],
            decision["compare_fields"],
        )
        await self.store.finish(
            owner_id, recall_id, decision_id, token, status, new_output, runs
        )
