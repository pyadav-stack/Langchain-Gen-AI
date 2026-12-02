
from dotenv import load_dotenv
from typing import Optional, Literal

from pydantic import BaseModel, Field
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

# 1. Load model
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.1,
        "do_sample": True,
        "max_new_tokens": 500
    }
)

model = ChatHuggingFace(llm=llm)


# 2. Define schema
class Review(BaseModel):
    key_themes: list[str] = Field(description="Key themes")
    summary: str = Field(description="Review summary")
    sentiment: Literal["pos", "neg"] = Field(description="Sentiment")
    pros: Optional[list[str]] = None
    cons: Optional[list[str]] = None
    name: Optional[str] = None


# 3. Create parser
parser = PydanticOutputParser(pydantic_object=Review)


# 4. Create prompt
prompt = PromptTemplate(
    template="""
You are a review analysis assistant.

Analyze the product review below.

Return ONLY a valid JSON object.
Do not return the JSON schema.
Do not explain your answer.
Do not include markdown code blocks.

The JSON must contain these fields:
- key_themes: list of strings
- summary: string
- sentiment: either "pos" or "neg"
- pros: list of strings or null
- cons: list of strings or null
- name: string or null

Review:
{review}

JSON output:
""",
    input_variables=["review"]
)


# 5. Create chain
chain = prompt | model | parser


# 6. Invoke
review_text = """
I recently upgraded to the Samsung Galaxy S24 Ultra.

The Snapdragon 8 Gen 3 processor makes everything lightning fast.
The 5000mAh battery easily lasts a full day.
The 200MP camera is stunning, but zoom beyond 30x loses quality.

However, the weight and size make it uncomfortable for one-handed use.
Samsung One UI still comes with bloatware.
The $1,300 price tag is also expensive.

Pros:
Powerful processor
Stunning camera
Long battery life
S-Pen support

Review by Nitish Singh
"""

result = chain.invoke({"review": review_text})

print(result)
print(type(result))
