from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]
Chroma_vector_store = Chroma(embedding_function=embeddings, collection_name="my_collection", persist_directory="chroma_db")
vector_store = Chroma_vector_store.add_documents(docs)

retriever = Chroma_vector_store.as_retriever(search_kwargs={"k": 2,"lambda_mult": 0.5}, search_type="mmr")

# query = "What is LangChain?"
query = "What is Chroma used for?"
results = retriever.invoke(query)
for doc in results:
    print("Content:", doc.page_content)

    