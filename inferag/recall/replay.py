"""Asks a model to decide again, and judges what comes back."""
import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple

from jsonschema.validators import validator_for
from referencing import Registry

from inferag.agents.openrouter_client import OpenRouterClient


def check_output(schema: Dict[str, Any], output: Any) -> None:
    """Raise ValueError unless the schema is valid and the output matches it."""
    try:
        validator = validator_for(schema)
        validator.check_schema(schema)
        # An empty registry stops "$ref" from fetching URLs.
        validator(schema, registry=Registry()).validate(output)
    except Exception as e:
        reason = getattr(e, "message", None) or str(e)
        raise ValueError(f"output doesn't match output_schema: {reason}"[:300]) from e


def build_prompt(case: Dict[str, Any], evidence: List[Dict[str, Any]]) -> str:
    """The text a decision is made from.

    An agent should use this too, or a replay asks a slightly different question.
    """
    sources = "\n\n".join(
        f"[{number}] {p['heading']}\n{p['content']}" if p["heading"]
        else f"[{number}] {p['content']}"
        for number, p in enumerate(evidence, start=1)
    )
    return f"Sources:\n\n{sources or 'None'}\n\nCase:\n\n{json.dumps(case, sort_keys=True)}"


def swap_evidence(evidence: List[Dict[str, Any]], source_id: int,
                  governing_version_id: Optional[int],
                  changes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return the evidence the decision should have had.

    `changes` holds the `old_id` of each changed passage and its `new` passage;
    either can be None.
    """
    replacements = {c["old_id"]: c["new"] for c in changes if c["old_id"] is not None}
    corrected = []
    for passage in evidence:
        if passage["source_id"] != source_id:
            corrected.append(passage)
        elif governing_version_id is None:
            continue
        elif passage["id"] not in replacements:
            corrected.append(passage)
        elif replacements[passage["id"]] is not None:
            corrected.append(replacements[passage["id"]])
    return corrected + [c["new"] for c in changes if c["old_id"] is None]


def classify(recorded: Dict[str, Any], old: List[Dict[str, Any]], new: List[Dict[str, Any]],
             fields: List[str]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Return the result of a replay, and the new output if the runs agree on one."""
    def pick(output):
        return {field: output.get(field) for field in fields}

    agreed = new[0] if all(pick(o) == pick(new[0]) for o in new) else None
    if any(pick(o) != pick(recorded) for o in old):
        return "unreproducible", agreed
    if agreed is None:
        return "uncertain", None
    return ("unchanged" if pick(agreed) == pick(recorded) else "changed"), agreed


async def replay(llm_client: OpenRouterClient, decision: Dict[str, Any],
                 corrected: List[Dict[str, Any]], runs: int,
                 limit: asyncio.Semaphore) -> List[Dict[str, Any]]:
    """Run a decision with its original and its corrected evidence."""
    async def run(arm, number, evidence):
        async with limit:
            result = await llm_client.decide(
                decision["model"], decision["instructions"],
                build_prompt(decision["input"], evidence), decision["output_schema"],
            )
        check_output(decision["output_schema"], result["output"])
        return {"arm": arm, "run": number, **result}

    return await asyncio.gather(*(
        run(arm, number, evidence)
        for arm, evidence in (("old", decision["evidence"]), ("new", corrected))
        for number in range(1, runs + 1)
    ))
