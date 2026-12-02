from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader ,PyPDFLoader,WebBaseLoader

from dotenv import load_dotenv

load_dotenv()
url = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/"
loader=WebBaseLoader(url)
docs=loader.load()
llm=ChatGroq(model="openai/gpt-oss-120b")
prompt = PromptTemplate(
    template='Write a 2-line summary of the following text: {text}',
    input_variables=['text']
)
parser = StrOutputParser()
print(docs[0].page_content)
chain = prompt | llm | parser
result = chain.invoke({'text': docs[0].page_content})
print(result)

