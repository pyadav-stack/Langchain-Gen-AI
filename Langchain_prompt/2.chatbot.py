from langchain_groq import ChatGroq

from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")
chathistory=[]
while True:
    input_user=input("you : ")
    chathistory.append(input_user)
    if input_user=='exit':
        break
    result=llm.invoke(chathistory)
    chathistory.append(result.content)
    print("Ai: ",result.content)
print(chathistory)