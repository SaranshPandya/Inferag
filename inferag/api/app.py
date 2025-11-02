from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
from inferag.agents.schemas import (
    SearchRequest, SearchResponse, QnARequest, QnAResponse,
    ExtractRequest, ExtractResponse
)
from inferag.core.inferag_service import InferagService

app = FastAPI(
    title="Inferag API",
    description="=search API for AI agents with searXNG and Ollama integration",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inferag_service = InferagService()

@app.get("/")
async def root():
    return {
        "message": "Welcome to the Inferag API",
        "version": "0.1.0",
        "endpoints": {
            "search": "/search",
            "qna": "/qna",
            "extract": "/extract"
        }
    }

@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    start_time = time.time()
    
    try:
        result = await inferag_service.search(
            query=request.query,
            include_answer=request.include_answer,
            include_raw_content=request.include_raw_content,
            max_results=request.max_results,
            include_domains=request.include_domains,
            exclude_domains=request.exclude_domains
        )
        
        result["response_time"] = time.time() - start_time
        return SearchResponse(**result)
        
    except Exception as e:
        return SearchResponse(
            query=request.query,
            error=str(e),
            results=[],
            response_time=time.time() - start_time
        )

@app.post("/qna", response_model=QnAResponse)
async def qna_search(request: QnARequest):
    start_time = time.time()
    
    try:
        result = await inferag_service.qna_search(
            query=request.query,
            max_results=request.max_results
        )
        
        result["response_time"] = time.time() - start_time
        return QnAResponse(**result)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"QnA search failed: {str(e)}"
        )

@app.post("/extract", response_model=ExtractResponse)
async def extract_content(request: ExtractRequest):
    try:
        results = await inferag_service.extract_content(request.urls)
        return ExtractResponse(results=results)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Content extraction failed: {str(e)}"
        )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": time.time()}

@app.on_event("shutdown")
async def shutdown_event():
    await inferag_service.close()
