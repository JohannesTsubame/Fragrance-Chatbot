from fastapi import FastAPI
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.customer_answer import customer_answer
from src.chatbot_answer import init_db, chatbot_answer
from typing import List, Tuple

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # which origins may call the API
    allow_methods=["*"],    # which HTTP methods (POST, GET, ...)
    allow_headers=["*"],    # which request headers (Content-Type, ...)
)

class question_from_js(BaseModel):
    question: str

@app.post("/rag/customer")
async def rag_customer(payload: question_from_js):
    history = []
    return customer_answer(question=payload.question, history=history)

class question_from_js_list(BaseModel):
    question: str
    history: list

@app.post("/api/v1/customer_chatbot")
async def rag_customer_list(payload: question_from_js_list):
    return customer_answer(question=payload.question, history=payload.history)

@app.post("/api/v1/chatbot")
async def chatbot_v1(payload: question_from_js_list):
    return chatbot_answer(question=payload.question, history=payload.history)