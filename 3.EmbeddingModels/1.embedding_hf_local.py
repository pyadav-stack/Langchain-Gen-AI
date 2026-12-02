from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# text="Hello, my dog is cute"
doc=[
    "hi i am paras yadav a Software Engineer",
    "learning generative and agentic ai ",
    "Rag using Laggraph"
]
# embedding = embeddings.embed_query(text)
embed=embeddings.embed_documents(doc)
print(str(embed))
