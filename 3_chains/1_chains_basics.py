from langchain_ollama import OllamaLLM
from langchain.schema.output_parser import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

llm = OllamaLLM(model="llama3.2:1b")

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a facts expert who knows facts about {animal}."),
        ("human", "Tell me {fact_count} facts."),
    ]
)

chain = prompt_template | llm | StrOutputParser()

result  = chain.invoke({"animal":"elephant","fact_count":1})

print(result)   