from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")
parser=StrOutputParser()
template=PromptTemplate(
    template="What is the capital of {country}?",
    input_variables=["country"]
)
chain=template | llm | parser
result=chain.invoke({"country": "France"})
print(result)
