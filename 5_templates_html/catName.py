from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate

def generate_pet_anme(animal_type,pet_color):
    llm=OllamaLLM(model="llama3.2:1b")

    prompt_template_name = PromptTemplate( 
        template="I have a {animal_type} provide 5 name with color {pet_color}.Only names for extra" 
        )
    
    chain = prompt_template_name | llm

    responce = chain.invoke({'animal_type': animal_type,'pet_color':pet_color})

    return responce

# if __name__ == "__main__":
#     print (generate_pet_anme("cat","purple"))