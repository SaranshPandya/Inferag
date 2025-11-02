#!/usr/bin/env python3
import uvicorn
from inferag.api.app import app

if __name__ == "__main__":
    uvicorn.run(
        "inferag.api.app:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )