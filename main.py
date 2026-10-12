from fastapi import FastAPI
from pydantic import BaseModel
from src.customer_answer import customer_answer

app = FastAPI()

class question_from_js(BaseModel):
    question: str

@app.post("/rag/customer")
async def rag_customer(payload: question_from_js):
    history = []
    return customer_answer(question=payload.question, history=history)

