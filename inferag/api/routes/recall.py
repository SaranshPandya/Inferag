"""Decision recall; see docs/technical-design.md."""
from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import AwareDatetime, BaseModel, Field

from inferag.agents.openrouter_client import OpenRouterClient
from inferag.api import auth
from inferag.recall.service import RecallService
from inferag.settings import DATABASE_URL
from inferag.storage.recall_store import RecallStore

router = APIRouter(tags=["recall"])
recall_service = RecallService(OpenRouterClient(), RecallStore(DATABASE_URL))

MAX_ID = 2**63 - 1
Id = Annotated[int, Path(ge=1, le=MAX_ID)]
Key = Annotated[str, Path(min_length=1, max_length=200)]
Name = Annotated[str, Field(min_length=1, max_length=200)]


async def recall_user(user_id: str = Depends(auth.current_user)) -> str:
    """Decisions hold customer data and replays spend credit, so login is a must."""
    if auth.AUTH_DISABLED:
        raise HTTPException(status_code=403, detail="Decision recall needs login turned on")
    return user_id


User = Annotated[str, Depends(recall_user)]


class VersionRequest(BaseModel):
    content: str = Field(min_length=1, max_length=1_000_000)
    effective_from: AwareDatetime

class DecisionRequest(BaseModel):
    external_id: Name
    agent: Name
    action: Name
    subject: Optional[Name] = None
    model: Name
    instructions: str
    input: Dict[str, Any]
    output_schema: Dict[str, Any]
    output: Dict[str, Any]
    compare_fields: List[str] = Field(min_length=1)
    evidence: List[Annotated[int, Field(ge=1, le=MAX_ID)]] = Field(min_length=1, max_length=200)
    occurred_at: AwareDatetime
    as_of: Optional[AwareDatetime] = None  # None means occurred_at

class DecisionsRequest(BaseModel):
    decisions: List[DecisionRequest] = Field(min_length=1, max_length=100)

class RecallRequest(BaseModel):
    source: Name
    reason: str = Field(min_length=1, max_length=1000)
    runs: int = Field(3, ge=1, le=5)

class ReplayRequest(BaseModel):
    limit: int = Field(5, ge=1, le=10)
    include_possible: bool = False

class ReviewRequest(BaseModel):
    verdict: Literal["fix", "keep"]
    note: Optional[str] = Field(None, max_length=2000)


def found(value, what: str):
    if value is None or value is False:
        raise HTTPException(status_code=404, detail=f"{what} not found")
    return value


@router.post("/sources/{key}/versions", status_code=201)
async def add_version(key: Key, request: VersionRequest, user_id: User):
    try:
        return await recall_service.add_version(
            user_id, key, request.content, request.effective_from
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

@router.get("/sources/{key}")
async def get_source(key: Key, user_id: User):
    return found(await recall_service.store.get_source(user_id, key), "Source")

@router.post("/sources/{key}/versions/{number}/retract", status_code=204)
async def retract_version(key: Key, number: Annotated[int, Path(ge=1, le=2**31 - 1)],
                          user_id: User):
    found(await recall_service.store.retract(user_id, key, number), "Version")

@router.post("/decisions")
async def log_decisions(request: DecisionsRequest, user_id: User):
    return {"results": await recall_service.log_decisions(
        user_id, [d.model_dump() for d in request.decisions]
    )}

@router.get("/decisions/{decision_id}")
async def get_decision(decision_id: Id, user_id: User):
    return found(await recall_service.store.get_decision(user_id, decision_id), "Decision")

@router.delete("/decisions/{decision_id}", status_code=204)
async def delete_decision(decision_id: Id, user_id: User):
    found(await recall_service.store.delete_decision(user_id, decision_id), "Decision")

@router.post("/recalls", status_code=201)
async def create_recall(request: RecallRequest, user_id: User):
    return found(await recall_service.store.create_recall(
        user_id, request.source, request.reason, request.runs
    ), "Source")

@router.get("/recalls/{recall_id}")
async def get_recall(recall_id: Id, user_id: User):
    return found(await recall_service.store.get_recall(user_id, recall_id), "Recall")

@router.get("/recalls/{recall_id}/items")
async def list_items(
    recall_id: Id, user_id: User,
    status: Optional[Literal[
        "pending", "unchanged", "changed", "uncertain", "unreproducible", "failed"
    ]] = None,
    after: Annotated[int, Query(ge=0, le=MAX_ID)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
):
    """Results in order of decision id. For the next page, pass the last one as `after`."""
    found(await recall_service.store.get_recall(user_id, recall_id), "Recall")
    return {"items": await recall_service.store.list_items(
        user_id, recall_id, status, after, limit
    )}

@router.get("/recalls/{recall_id}/items/{decision_id}")
async def get_item(recall_id: Id, decision_id: Id, user_id: User):
    return found(await recall_service.store.get_item(user_id, recall_id, decision_id), "Result")

@router.post("/recalls/{recall_id}/replay")
async def replay(recall_id: Id, request: ReplayRequest, user_id: User):
    """Replay the next few items. Call again until `remaining` is 0.

    If `processed` is 0 but some remain, another request is working on them.
    """
    found(await recall_service.store.get_recall(user_id, recall_id), "Recall")
    return await recall_service.replay_items(
        user_id, recall_id, request.limit, request.include_possible
    )

@router.post("/recalls/{recall_id}/items/{decision_id}/review", status_code=204)
async def review(recall_id: Id, decision_id: Id, request: ReviewRequest, user_id: User):
    reviewed = await recall_service.store.review(
        user_id, recall_id, decision_id, request.verdict, request.note
    )
    if reviewed is False:
        raise HTTPException(status_code=409, detail="Not replayed yet")
    found(reviewed, "Result")
