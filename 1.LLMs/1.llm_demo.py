from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm = OpenAI(model='gpt-4.1-mini')

result=llm.invoke("what is the capital of canada?")
print(result)

# LangChain integrations by provider

# Provider	  Python package	       Chat model class
# OpenAI	  langchain_openai	        ChatOpenAI
# Anthropic   langchain_anthropic	    ChatAnthropic
# Google	  langchain_google_genai	ChatGoogleGenerativeAI
# Groq	      langchain_groq	         ChatGroq
# AWS Bedrock	langchain_aws	        ChatBedrock
# Ollama	   langchain_ollama	        ChatOllama
# Mistral	  langchain_mistralai	    ChatMistralAI
# HuggingFace	langchain_huggingface	  ChatHuggingFace
