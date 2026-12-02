from langchain_core.prompts import ChatPromptTemplate ,MessagesPlaceholder
from langchain_core.messages import SystemMessage,HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")

chat_temp=ChatPromptTemplate([
    ('system',"you are a healpful {domain} expert"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human","Explain in simple terms, what is {topic}")
    
])
chat_history=[]
with open("chat_history.txt",'r') as file:
    chat_history.extend(file.readlines()) 
while True:
    input_user=input("you : ")
    if(input_user=='exit'):
        break
    chat_history.append("human :"+" : "+input_user)
    prompt=chat_temp.invoke({"domain":"cricketer","chat_history":chat_history,"topic":input_user})
    result=llm.invoke(prompt)
    chat_history.append("AI :"+" : "+result.content)
    print(result.content)
print(chat_history)
