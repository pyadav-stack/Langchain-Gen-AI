# from langchain_groq import ChatGroq
from dotenv import load_dotenv
# from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import WikipediaRetriever
# from langchain_chroma import Chroma

load_dotenv()
# llm=ChatGroq(model="openai/gpt-oss-120b")
query="the difference between indian, pakistani and bangladeshi culture, food, and language"
wikipedia_retriever=WikipediaRetriever(top_k_results=3,lang="en")
result=wikipedia_retriever.invoke(query)

for doc in result:
    print("Content:", doc.page_content[:500])
    # print("Metadata:", doc.metadata)
    # print("-" * 50)