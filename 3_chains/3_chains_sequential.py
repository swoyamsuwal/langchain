from langchain_ollama import OllamaLLM
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda

llm = OllamaLLM(model="llama3.2:1b")

animal_facts_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a facts expert who knows facts about {animal}."),
        ("human", "Tell me {fact_count} facts."),
    ]
)

translation_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a translator and convert the provided text into {language}."),
        ("human", "Translate the following text to {language}: {text}"),
    ]
)

prepare_for_translation = RunnableLambda(lambda output:{"text": output,"language":"french"})

chain =  animal_facts_template | llm | StrOutputParser() | prepare_for_translation | translation_template | llm | StrOutputParser()

result = chain.invoke({"animal":"cat","fact_count":2})

print(result)