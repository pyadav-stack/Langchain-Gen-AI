from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from dotenv import load_dotenv
from pydantic import BaseModel
load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()

prompt1=PromptTemplate(template=" what is the capital of {country} ",input_variables=["country"])
                    #    partial_variables={'format_instruction': parser.get_format_instructions()})

prompt2=PromptTemplate(template=" what is the population of {capital} ",input_variables=["capital"])
                    #    partial_variables={'format_instruction': parser.get_format_instructions()})

chain = prompt1 | llm | parser | prompt2 | llm | parser
result=chain.invoke({"country": "France"})
print(result)

