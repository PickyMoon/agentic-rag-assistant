from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
)

from pathlib import Path
import uuid

from app.rag.rag_service import (
    build_index,
    list_documents,
    delete_document,
    DocumentNotFoundError,
)
from pydantic import BaseModel
from fastapi.responses import StreamingResponse


from app.llm import (
    chat_with_llm,
    stream_chat_with_llm,
    #agent_chat（因为使用langgraph先不需要从llm用agent_chat了）
    rag_chat,
)
#langgraph
from app.agent_graph import (
    langgraph_agent_chat,
    delete_thread_memory,
)

app = FastAPI(
    title="Agentic RAG Assistant",
    version="0.2.0",
)

#上传文件功能
UPLOAD_DIR = Path(
    "data/documents"
)

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# 用户发送给 /chat 的数据格式
class ChatRequest(BaseModel):
    question: str

#LLM自己决定使用什么工具，计算器，时间，还是查找文档
class AgentRequest(BaseModel):
    question: str
    thread_id: str
    document_id: str | None = None
##到这
class RagRequest(BaseModel):
    question: str
    document_id: str | None = None



# /chat 返回给用户的数据格式
class ChatResponse(BaseModel):
    answer: str
    category: str
    confidence: float


@app.get("/")
async def root():
    return {
        "message": "Agentic RAG Assistant is running"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok"
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        result = await chat_with_llm(request.question)

        return ChatResponse(
            answer=result.answer,
            category=result.category,
            confidence=result.confidence,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
    
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        stream_chat_with_llm(request.question),
        media_type="text/plain; charset=utf-8",
    )

@app.post("/agent")
async def agent(
    request: AgentRequest,
):

    try:

        #answer = await agent_chat(未使用langgraph的旧loop
        answer = await langgraph_agent_chat(
            question=request.question,
            thread_id=request.thread_id,
            document_id=request.document_id,
        )

        return {
            "answer": answer
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
    
@app.post("/threads")
async def create_thread():

    thread_id = str(
        uuid.uuid4()
    )

    return {
        "thread_id": thread_id,
        "message": "Thread created successfully.",
    }


@app.post("/rag")
async def rag(
    request: RagRequest,
):

    try:

        answer = await rag_chat(
            question=request.question,
            document_id=request.document_id,
        )

        return {
            "answer": answer
        }

    except DocumentNotFoundError as e:

        raise HTTPException(
            status_code=404,
            detail=str(e),
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
    

#上传文件接口
@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
):
    try:

        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required.",
            )

        if not file.filename.lower().endswith(
            ".pdf"
        ):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported.",
            )

        file_id = str(
            uuid.uuid4()
        )

        safe_filename = (
            f"{file_id}_{file.filename}"
        )

        file_path = (
            UPLOAD_DIR
            / safe_filename
        )

        content = await file.read()

        with open(
            file_path,
            "wb",
        ) as saved_file:
            saved_file.write(
                content
            )

        document_id = build_index(
            pdf_path=str(
                file_path
            ),
            source_name=file.filename,
        )

        return {
            "message": (
                "Document uploaded successfully."
            ),
            "document_id": document_id,
            "filename": file.filename,
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
    
#文档上传管理
@app.get("/documents")
async def get_documents():

    try:

        documents = list_documents()

        return {
            "documents": documents,
            "count": len(
                documents
            ),
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

@app.delete(
    "/documents/{document_id}"
)
async def remove_document(
    document_id: str,
):

    try:

        delete_document(
            document_id=document_id
        )

        return {
            "message": (
                "Document deleted successfully."
            ),
            "document_id": document_id,
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
    
#删除线程
@app.delete(
    "/threads/{thread_id}"
)
async def delete_thread(
    thread_id: str,
):

    try:

        await delete_thread_memory(
            thread_id=thread_id
        )

        return {
            "message": (
                "Thread memory deleted successfully."
            ),
            "thread_id": thread_id,
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e),
        )