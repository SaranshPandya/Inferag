from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import time
from typing import List
from inferag.agents.schemas import (
    SearchRequest, SearchResponse, QnARequest, QnAResponse,
    ExtractRequest, ExtractResponse,
    DocumentInfo, UploadError, UploadResponse
)
from inferag.core.inferag_service import InferagService
from inferag.extraction.file_extractor import ExtractionError
from inferag.settings import MAX_UPLOAD_MB

app = FastAPI(
    title="Inferag API",
    description="Answers questions from uploaded documents and, optionally, the web",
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
            "documents": "/documents",
            "search": "/search",
            "qna": "/qna",
            "extract": "/extract"
        }
    }

@app.post("/documents", response_model=UploadResponse)
async def upload_documents(files: List[UploadFile]):
    documents, errors = [], []
    
    for file in files:
        filename = file.filename or "untitled"
        try:
            if file.size > MAX_UPLOAD_MB * 1024 * 1024:
                raise ExtractionError(f"File is larger than {MAX_UPLOAD_MB} MB")
            documents.append(
                await inferag_service.document_retriever.ingest(filename, await file.read())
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
async def list_documents():
    return await asyncio.to_thread(inferag_service.document_store.list)

@app.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: str):
    if not await asyncio.to_thread(inferag_service.document_store.delete, document_id):
        raise HTTPException(status_code=404, detail="Document not found")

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
async def qna_search(request: QnARequest):
    start_time = time.time()
    
    try:
        result = await inferag_service.qna_search(
            query=request.query,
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
