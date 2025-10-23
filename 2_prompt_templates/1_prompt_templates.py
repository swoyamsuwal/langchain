from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# Choose a LLM model
llm = OllamaLLM(model="llama3.2:1b")

template = "Write a  {tone} email to {company} expressing interest in the {position} position, mentioning {skill} as a key string. Keep it to 4 lines max"

prompt_template = ChatPromptTemplate.from_template(template)

prompt = prompt_template.invoke({
    "tone": "energetic",
    "company": "samsung",
    "position":"AI Engineer",
    "skill":"AI"
})


result = llm.invoke(prompt)
print(result)