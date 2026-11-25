from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.customer_answer import customer_answer
from typing import List, Tuple

app = FastAPI()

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

@app.post("/rag/customer_list")
async def rag_customer_list(payload: question_from_js_list):
    return customer_answer(question=payload.question, history=payload.history)


class User(BaseModel):
    role: str

@app.post("/role")
async def user_role(from_user: User):
    pass