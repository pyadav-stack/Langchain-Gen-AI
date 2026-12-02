from langchain_core.runnables.base import RunnableParallel
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from dotenv import load_dotenv
# from langchain.sch

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")

parser=StrOutputParser()

prompt_1 = PromptTemplate(
    template="Generate 5 bullet point notes from the following text: \n  '{text}'",
    input_variables=["text"],
)

prompt_2 = PromptTemplate(
    template="Generate 5 questions and answers (FAQ) from the following text: \n  '{text}'",
    input_variables=["text"],
)
prompt_3 = PromptTemplate(
    template="Combine the notes and FAQ into a single document. \n  '{notes}' \n  '{faq}'",
    input_variables=["notes", "faq"],
)
chain1 = RunnableParallel({
    'notes': prompt_1 | llm | parser,
    'faq': prompt_2 | llm | parser
})
chain2 = prompt_3 | llm | parser
chain_comb= chain1 | chain2
result= chain_comb.invoke({"text": "Cricket"})
print(result)