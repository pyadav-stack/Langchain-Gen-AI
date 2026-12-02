from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from pydantic import BaseModel,Field

load_dotenv()
llm=ChatGroq(model="openai/gpt-oss-safeguard-20b")

class Person(BaseModel):
    name: str = Field(description = "Name of the person")
    age: int = Field(description = "Age of the person")
    city: str = Field(description = "City where the person lives")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="Generate the name, age and city of a fictional {place} person. \n {format_instructions}",
    input_variables=["place"],
    partial_variables={'format_instructions': parser.get_format_instructions}
)

chain = template | llm | parser
result=chain.invoke({"place": "India"})
print(result)
