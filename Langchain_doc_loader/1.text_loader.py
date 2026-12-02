from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader 

from dotenv import load_dotenv

load_dotenv()

loader=TextLoader("info.txt")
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

