from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_ollama import OllamaLLM

# 1. Prompt template
prompt_template = PromptTemplate(
    input_variables=["topic"],
    template="Give a short summary about {topic}."
)

# 2. LLM
llm = OllamaLLM(model="llama3.2:1b")

# 3. Create chain
chain = LLMChain(prompt=prompt_template, llm=llm)

# 4. Run
output = chain.run({"topic": "dogs"})
print(output)
