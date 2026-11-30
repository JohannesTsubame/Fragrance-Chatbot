
from pathlib import Path

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from src.make_chatbot_chunk_v1 import make_chunk

import time

import os
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_PATH = BASE_DIR / "chroma_db"

query_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_QUERY",
)

vectorstore = Chroma(
    collection_name="chatbot_docs",
    embedding_function=query_embeddings,
    persist_directory=str(CHROMA_DB_PATH)
)

def init_db():
    count = vectorstore._collection.count()
    print("Chroma doc count:", count)
    if count == 0:
        print("Vector DB empty, ingesting corpus...")
        n = make_chunk()
        print(f"Ingested {n} chunks, doc count now:", vectorstore._collection.count())

def retrieve_with_scores(query: str)->str:
    """
    find the 5 chunk with the most similiarty to the query
    then filter out chunk that have score lower than  0.60
    then return the combined page content of all chunk as context 
    """

    print("EMBEDDING QUERY:", repr(query), type(query))

    results = vectorstore.similarity_search_with_relevance_scores(
        query=query,
        k=5
    )

    docs = []

    for doc, score, in results:
        if score < 0.00:
            continue
        doc.metadata["score"] = score
        docs.append(doc)

    context = "\n\n".join(doc.page_content for doc in docs)

    return context

# Fallback to original question if the rewritten question is bad
def safe_retrieve(query: str, retries: int = 2) -> str:
    for attempt in range(retries + 1):
        try:
            return retrieve_with_scores(query=query)
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)

llm = ChatGoogleGenerativeAI(
    model=os.getenv("CHAT_MODEL"),
    temperature=0
)

# Prompt for first convo
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful customer support assistant. "
     "Answer the question using ONLY the context below. "
     "If the context does not contain the answer, say you don't know and apologize for it. "
     "If you don't know the answer then guide the user to human customer service with phone number +62 895-7012-27254 "
     "Reply in the same language as the question.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# Rewrite prompt to fit the chunks 
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the "
     "question so it can be understood without the history. "
     "Do NOT answer it. If it is already standalone, return it unchanged. "
     "Keep the same language."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
]) 

max_convo = 6 # Max question/answer pair to remember
fallback = (
    "Maaf, saya tidak menemukan informasi yang relevan. "
    "Mohon hubungi customer service (+62 895-7012-27254)"
)

def chatbot_answer(question: str, history: list)->dict:
    """
    Get context based around chunks that are similiar to the question
    then use the context as material for the LLM to answer
    return fallback reply if no chunk found that fits

    if the question might not fit the chunks but is still relevant
    then rewrite the prompt to fit the chunks 
    """

    standalone = question

    # Check if theres conversation history
    if history:
        try:
            rewritten = (rewrite_prompt | llm).invoke(
                {"history": history, "question": question}
            ).text
            # .text may be a method in older langchain-core versions
            if callable(rewritten):
                rewritten = rewritten()
            if isinstance(rewritten, str) and rewritten.strip():
                standalone = rewritten.strip()
        except Exception as e:
            print("Rewrite failed, using original question:", e)

    print("REWRITTEN:", repr(standalone))

    context = safe_retrieve(standalone)

    if not context.strip():
        reply = fallback 
    else:
        reply = (prompt | llm).invoke({
            "context": context,
            "history": history,
            "question": question,
        }).text

    # Save question/answer pair to history
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=reply))

    del history[:-max_convo * 2]

    reply_json = {
        "answer" : reply,
        "history" : history
    }

    return reply_json