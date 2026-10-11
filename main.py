from fastapi import FastAPI
from src.customer_answer import customer_answer

app = FastAPI()

@app.post("/rag/customer")
async def rag_customer(question: str):
    history = []
    return customer_answer(question=question, history=history)

