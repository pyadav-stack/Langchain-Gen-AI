from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]
Chroma_vector_store = Chroma(embedding_function=embeddings, collection_name="my_collection", persist_directory="chroma_db")
vector_store = Chroma_vector_store.add_documents(documents)

retriever = Chroma_vector_store.as_retriever(search_kwargs={"k": 2})

# query = "What is LangChain?"
query = "What is Chroma used for?"
results = retriever.invoke(query)
for doc in results:
    print("Content:", doc.page_content)

    