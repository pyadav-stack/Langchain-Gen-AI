# Relevant health & wellness documents
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm=ChatGroq(model="openai/gpt-oss-120b")
all_docs = [
    Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression.", metadata={"source": "H1"}),
    Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.", metadata={"source": "H2"}),
    Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation.", metadata={"source": "H3"}),
    Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.", metadata={"source": "H4"}),
    Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.", metadata={"source": "H5"}),
    Document(page_content="The solar energy system in modern homes helps balance electricity demand.", metadata={"source": "I1"}),
    Document(page_content="Python balances readability with power, making it a popular system design language.", metadata={"source": "I2"}),
    Document(page_content="Photosynthesis enables plants to produce energy by converting sunlight.", metadata={"source": "I3"}),
    Document(page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.", metadata={"source": "I4"}),
    Document(page_content="Black holes bend spacetime and store immense gravitational energy.", metadata={"source": "I5"}),
    Document(page_content="Stretching daily improves flexibility, reduces injury risk, and promotes circulation.", metadata={"source": "H6"}),
    Document(page_content="Limiting screen time before bed enhances melatonin production and sleep quality.", metadata={"source": "H7"}),
    Document(page_content="Strength training increases bone density and supports long-term mobility.", metadata={"source": "H8"}),
    Document(page_content="High-fiber diets support digestive health and regulate blood sugar levels.", metadata={"source": "H9"}),
    Document(page_content="Laughter reduces stress hormones and boosts immune response.", metadata={"source": "H10"}),
]
Chroma_vector_store = Chroma.from_documents(documents=all_docs, embedding=embeddings, collection_name="my_collection", persist_directory="chroma_db")
# vector_store = Chroma_vector_store.add_documents(all_docs)

# retriever = Chroma_vector_store.as_retriever(search_kwargs={"k": 2,"lambda_mult": 0.5}, search_type="mmr")
multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=Chroma_vector_store.as_retriever(search_kwargs={"k": 4}), # returns one extra result
    llm=llm
)
# query = "What is LangChain?"
query = "What is Chroma used for?"
results = multiquery_retriever.invoke(query)
for doc in results:
    print("Content:", doc.page_content)
    


