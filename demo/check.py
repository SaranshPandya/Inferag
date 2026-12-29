"""Runs the demo without the page and measures it: python -m demo.check [--live]"""
import argparse
import asyncio
import sys

from demo.agent import OWNER, create_service, run_agent
from demo.scenario import CHANGE_DATE, NEW_DAYS, OLD_DAYS, SOURCE, policy, right_answer


async def check(live: bool) -> bool:
    service, model = create_service(live)
    try:
        print(f"Model: {model}")
        print(f"Logged {await run_agent(service)} decisions")
        await service.add_version(OWNER, SOURCE, policy(NEW_DAYS), CHANGE_DATE)
        recall = await service.store.create_recall(OWNER, SOURCE, "30 days since 1 April", 3)
        print(f"Saw the refund rule: {recall['saw_changed']}")
        print(f"Should have used the new one: {recall['direct']}")

        remaining = recall["direct"]
        while remaining:
            step = await service.replay_items(OWNER, recall["id"], 10, False)
            remaining = step["remaining"]
            print(f"\rRechecking, {remaining} left ", end="", flush=True)
            if not step["processed"]:
                await asyncio.sleep(5)
        items = await service.store.list_items(OWNER, recall["id"], None, 0, 200)
    finally:
        await service.llm_client.close()

    settled = [i for i in items if i["status"] in ("changed", "unchanged")]
    # The rule is known, so each result can be checked against the truth.
    right = sum(
        (i["status"] == "changed") == (i["output"] != right_answer(i["input"], NEW_DAYS))
        for i in settled
    )
    first_right = sum(i["output"] == right_answer(i["input"], OLD_DAYS) for i in items)
    changed = sum(i["status"] == "changed" for i in items)
    unsure = len(items) - len(settled)
    accuracy = right / len(settled) if settled else 0
    print(f"\rWould change: {changed} (a perfect agent and recheck give 31)")
    print(f"Agent followed the old policy correctly: {first_right} of {len(items)}")

    checks = [
        ("Found every affected decision", f"{len(items)} of 80", len(items) == 80),
        ("Recheck was right when sure", f"{accuracy:.0%}, target 95%", accuracy >= 0.95),
        ("Left to a person as unsure", f"{unsure / len(items):.0%}, target under 10%",
         unsure / len(items) < 0.1),
    ]
    if not live:
        checks.append(("Simulated model gives exactly 31", str(changed), changed == 31))
    print()
    for name, value, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {value}")
    return all(passed for _, _, passed in checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="use OPENROUTER_MODEL; about 680 model calls")
    sys.exit(0 if asyncio.run(check(parser.parse_args().live)) else 1)
