from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter ,RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-120b")
# loader = TextLoader("Langchain_doc_loader/info.txt")
# docs = loader.load()
docs = """
Pakistan, officially the Islamic Republic of Pakistan, is a country in South Asia. It is the fifth-most populous country, 
with a population of over 241.5 million, having the second-largest Muslim population as of 2023. Islamabad is the nation's capital,
 while Karachi is its largest city and financial centre. Pakistan is the 33rd-largest country by area. 
 Bounded by the Arabian Sea on the south, the Gulf of Oman on the southwest, and the Sir Creek on the southeast, 
 shares land borders with India to the east; Afghanistan to the west; Iran to the southwest; and China to the northeast. 
 It shares a maritime border with Oman in the Gulf of Oman, and is separated from Tajikistan in the northwest by 
 Afghanistan's narrow Wakhan Corridor.
"""
splitter = CharacterTextSplitter(separator=" ", chunk_size=50, chunk_overlap=2)
splits = splitter.split_text(docs)

# for c in splits:
#     print(c)
print("number of chunks", len(splits))
print(splits[0])
