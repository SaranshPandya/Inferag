from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import json
import logging
import time
from typing import List
from inferag.agents.schemas import (
    SearchRequest, SearchResponse, QnARequest, QnAResponse, StreamRequest,
    ExtractRequest, ExtractResponse,
    DocumentInfo, UploadError, UploadResponse
)
from inferag.api.auth import current_user
from inferag.core.inferag_service import InferagService
from inferag.extraction.file_extractor import ExtractionError
from inferag.settings import MAX_UPLOAD_MB
from inferag.storage.document_store import StoreError

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Inferag API",
    description="Answers questions from uploaded documents and, optionally, the web",
    version="0.1.0"
)

# Must stay above the CORS middleware, which then wraps it. Browsers hide error
# responses without CORS headers, so a crash would look like an unreachable API.
@app.middleware("http")
async def report_crashes(request, call_next):
    try:
        return await call_next(request)
    except Exception:
        logger.exception("Unhandled error")
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # safe because logins are bearer tokens, not cookies
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

inferag_service = InferagService()

@app.exception_handler(StoreError)
async def store_error(request, error):
    return JSONResponse({"detail": str(error)}, status_code=503)

@app.get("/")
async def root():
    return {
        "message": "Welcome to the Inferag API",
        "version": "0.1.0",
        "endpoints": {
            "documents": "/documents",
            "search": "/search",
            "qna": "/qna",
            "qna_stream": "/qna/stream",
            "extract": "/extract"
        }
    }

@app.post("/documents", response_model=UploadResponse)
async def upload_documents(files: List[UploadFile], user_id: str = Depends(current_user)):
    documents, errors = [], []
    
    for file in files:
        filename = file.filename or "untitled"
        try:
            if file.size > MAX_UPLOAD_MB * 1024 * 1024:
                raise ExtractionError(f"File is larger than {MAX_UPLOAD_MB} MB")
            documents.append(
                await inferag_service.document_retriever.ingest(
                    user_id, filename, await file.read()
                )
            )
        except ExtractionError as e:
            errors.append(UploadError(filename=filename, error=str(e)))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ingesting {filename} failed: {str(e)}")
    
    if not documents:
        raise HTTPException(
            status_code=422,
            detail="; ".join(f"{e.filename}: {e.error}" for e in errors)
        )
    return UploadResponse(documents=documents, errors=errors)

@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents(user_id: str = Depends(current_user)):
    return await inferag_service.document_store.list(user_id)

@app.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: str, user_id: str = Depends(current_user)):
    if not await inferag_service.document_store.delete(user_id, document_id):
        raise HTTPException(status_code=404, detail="Document not found")

@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest, user_id: str = Depends(current_user)):
    start_time = time.time()
    
    try:
        result = await inferag_service.search(
            query=request.query,
            user_id=user_id,
            include_answer=request.include_answer,
            include_raw_content=request.include_raw_content,
            max_results=request.max_results,
            include_domains=request.include_domains,
            exclude_domains=request.exclude_domains,
            web_search=request.web_search,
            document_ids=request.document_ids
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
async def qna_search(request: QnARequest, user_id: str = Depends(current_user)):
    start_time = time.time()
    
    try:
        result = await inferag_service.qna_search(
            query=request.query,
            user_id=user_id,
            max_results=request.max_results,
            web_search=request.web_search,
            document_ids=request.document_ids
        )
        
        result["response_time"] = time.time() - start_time
        return QnAResponse(**result)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"QnA search failed: {str(e)}"
        )

@app.post("/qna/stream")
async def qna_stream(request: StreamRequest, user_id: str = Depends(current_user)):
    """Answer as newline-delimited JSON events, while the answer is being written.

    `sources`, any number of `delta`, `done`, then `follow_ups` if there are sources.
    `error` can come at any point and is the last event.
    """
    async def events():
        try:
            async for event in inferag_service.stream_answer(
                query=request.query,
                user_id=user_id,
                history=[turn.model_dump() for turn in request.history],
                max_results=request.max_results,
                web_search=request.web_search,
                document_ids=request.document_ids
            ):
                yield json.dumps(event) + "\n"
        except Exception as e:
            # The status was already sent, so the error has to be an event.
            logger.exception("Streaming an answer failed")
            yield json.dumps({"type": "error", "detail": str(e)}) + "\n"

    return StreamingResponse(
        events(), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )

@app.post("/extract", response_model=ExtractResponse)
async def extract_content(request: ExtractRequest, user_id: str = Depends(current_user)):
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
