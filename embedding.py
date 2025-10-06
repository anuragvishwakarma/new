import boto3
from langchain_community.embeddings import BedrockEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader
from langchain_community.vectorstores import FAISS
import glob

# --- 1. Initialize Bedrock Client and Embeddings ---
# Make sure your SageMaker execution role has permissions for Bedrock
bedrock_client = boto3.client(service_name='bedrock-runtime', region_name='us-east-1')
bedrock_embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v1",
    client=bedrock_client
)

# --- 2. Load Documents ---
# Load all PDF and CSV files from the local SageMaker directory
all_files = glob.glob("*.pdf") + glob.glob("*.csv")
all_docs = []
for file_path in all_files:
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".csv"):
        loader = CSVLoader(file_path=file_path, csv_args={'delimiter': ';'})
    
    docs = loader.load()
    # Add source metadata to each document for citation
    for doc in docs:
        doc.metadata['source'] = file_path
    all_docs.extend(docs)

print(f"Loaded {len(all_docs)} document chunks from {len(all_files)} files.")

# --- 3. Split Documents into Chunks ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunked_docs = text_splitter.split_documents(all_docs)
print(f"Split documents into {len(chunked_docs)} chunks.")


# --- 4. Create and Save FAISS Vector Store ---
# This will take some time as it calls the Bedrock API for each chunk
vectorstore_faiss = FAISS.from_documents(
    documents=chunked_docs,
    embedding=bedrock_embeddings
)

# Save the vector store locally in the SageMaker instance
vectorstore_faiss.save_local("faiss_index")
print("FAISS index created and saved locally.")