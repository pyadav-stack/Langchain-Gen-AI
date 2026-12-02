from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader ,DirectoryLoader,PyPDFLoader

from dotenv import load_dotenv

load_dotenv()

loader=DirectoryLoader(path="Langchain Document Loaders/pdfs", glob="*.pdf", loader_cls=PyPDFLoader)
docs=loader.lazy_load()
llm=ChatGroq(model="openai/gpt-oss-120b")
prompt = PromptTemplate(
    template='Write a 2-line summary of the following text: {text}',
    input_variables=['text']
)
parser = StrOutputParser()
print(docs)
docs = loader.lazy_load()

for doc in docs:
    print(doc.page_content[:500])
    print(doc.metadata)
# result = chain.invoke({'text': docs[0].page_content})
# print(result)

