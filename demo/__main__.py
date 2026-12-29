import argparse
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse

from demo.agent import OWNER, create_service, run_agent
from demo.scenario import CHANGE_DATE, NEW_DAYS, OLD_DAYS, SOURCE, policy
from inferag.api.routes import recall


def create_app(live: bool = False) -> FastAPI:
    """The real recall API, with made-up data and no login. For this computer only."""
    service, model = create_service(live)
    recall.recall_service = service

    @asynccontextmanager
    async def lifespan(app):
        print(f"The agent is deciding 200 cases with {model} ...")
        await run_agent(service)
        yield
        await service.llm_client.close()

    app = FastAPI(title="Decision recall demo", lifespan=lifespan)
    app.include_router(recall.router)
    app.dependency_overrides[recall.recall_user] = lambda: OWNER

    @app.get("/", include_in_schema=False)
    async def page():
        return FileResponse(Path(__file__).with_name("page.html"))

    @app.get("/demo", include_in_schema=False)
    async def settings():
        return {
            "live": live, "model": model, "source": SOURCE, "policy": policy(OLD_DAYS),
            "old_days": OLD_DAYS, "new_days": NEW_DAYS, "date": CHANGE_DATE.date(),
        }

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m demo", description="Decision recall demo")
    parser.add_argument("--live", action="store_true",
                        help="use OPENROUTER_MODEL instead of the simulated model; this costs money")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    print(f"Open http://localhost:{args.port} once it has started")
    uvicorn.run(create_app(args.live), host="127.0.0.1", port=args.port, log_level="warning")
