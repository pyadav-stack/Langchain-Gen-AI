from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")

message=[
    SystemMessage(content="how can i assist you today"),
    HumanMessage(content="5 most famous person in india ")
]

result=llm.invoke(message)
message.append(AIMessage(content=result.content))
print(message)



