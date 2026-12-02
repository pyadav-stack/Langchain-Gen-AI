from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter ,RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")
# loader = TextLoader("Langchain_doc_loader/info.txt")
# docs = loader.load()
# loader=PyPDFLoader(r"..\Langchain_doc_loader\Langchain Document Loaders\Arsalan_Ali_Resume_2025.pdf")
loader=PyPDFLoader("Arsalan_Ali_Resume_2025.pdf")
docs=loader.load()
splitter = RecursiveCharacterTextSplitter( chunk_size=50, chunk_overlap=2)
splits = splitter.split_documents(docs)

for c in splits:
    print(c)
print("number of chunks", len(splits))

