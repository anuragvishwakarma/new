from langchain_core.tools import tool

# Load the locally saved FAISS index
vectorstore = FAISS.load_local(
    "faiss_index", 
    bedrock_embeddings, 
    allow_dangerous_deserialization=True # Required for FAISS
)
retriever = vectorstore.as_retriever()

@tool("knowledge_base_retriever")
def knowledge_base_retriever(query: str) -> List[dict]:
    """
    Retrieves relevant information from the equipment manuals and maintenance logs.
    Use this to answer any questions about maintenance procedures, schedules, or history.
    """
    docs = retriever.invoke(query)
    return [doc.to_json() for doc in docs]

tools = [knowledge_base_retriever]