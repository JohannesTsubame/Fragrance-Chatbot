
from pathlib import Path

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from google import genai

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
    collection_name="customer_docs",
    embedding_function=query_embeddings,
    persist_directory=str(CHROMA_DB_PATH)
)

def retrieve_with_scores(query: str)->str:
    """
    find the 5 chunk with the most similiarty to the query
    then filter out chunk that have score lower than  0.60
    then return the combined page content of all chunk as context 
    """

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
     "If the context does not contain the answer, say you don't know. "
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
    "Mohon hubungi customer service (+62 812-3456-7890)"
)

def answer(question: str, history: list)->str:
    """
    Get context based around chunks that are similiar to the question
    then use the context as material for the LLM to answer
    return fallback reply if no chunk found that fits

    if the question might not fit the chunks but is still relevant
    then rewrite the prompt to fit the chunks 
    """
    # Check if theres conversation history
    if history: 
        # Rewrite the prompt so that it fits the chunks
        standalone = (rewrite_prompt | llm).invoke(
            {"history": history, "question": question}
        ).text
        print("REWRITTEN:", repr(standalone), type(standalone))
    else:
        standalone = question

    context = retrieve_with_scores(question)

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

    return reply

if __name__ == "__main__":
    try:
        history = []
        while True:
            user_input = input("> ")
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nCONNECTION TERMINATED")
                break

            response = answer(question=user_input, history=history)
            print("< ", response)
    except KeyboardInterrupt:
        print("\nCONNECTION TERMINATED")
    # tests = [
    #     "test",
    #     "apa kebijakan data dan privasi toko ini",
    #     "Bagaimana kebijakan data dan privasi di toko Fragrance de la Vie?",
    # ]

    # for t in tests:
    #     try:
    #         v = query_embeddings.embed_query(t)
    #         print("OK  ", len(v), "|", t)
    #     except Exception as e:
    #         print("FAIL", "|", t, "|", str(e)[:80])

        
    # client = genai.Client()   # reads GOOGLE_API_KEY from the environment
    # r = client.models.embed_content(
    #     model="gemini-embedding-001",
    #     contents="Bagaimana kebijakan data dan privasi di toko Fragrance de la Vie?",
    # )
    # print(len(r.embeddings[0].values))

    # history = []
    # print(answer("Bagaimana saya login", history))
    # time.sleep(0.352)
    # print(answer("Berapa lama proses nya?", history))