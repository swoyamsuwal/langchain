from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate

def generate_template_mail(user_prompt):
    llm=OllamaLLM(model="llama3.2:1b")

    prompt_template_name = PromptTemplate( 
       template = (
                "You are an expert designer in creating HTML email templates. "
                "Generate a simple, clean, and fully functional HTML email template "
                "in a single file with both HTML and CSS included. "
                "All CSS must be written inside <style> tags in the same file (no external files). "
                "The template should be lightweight and suitable for all major email clients. "
                "User description: {user_prompt} "
                "Output only the final code starting with <!DOCTYPE html> and ending with </html>. "
                "Do not include Markdown formatting, code blocks, explanations, comments, or external scripts/links. "
                "Only use the information explicitly provided by the user; do not add or invent any content beyond what is given."
                "If a link is provided, include a button; if no link is provided, do not create a button."
                "Make the template visually impressive using only the provided information by improving typography, spacing, alignment, hierarchy, and subtle styling like borders, shadows, or dividers, but do not add any extra text or images."
            )
    )
    chain = prompt_template_name | llm

    responce = chain.invoke({'user_prompt': user_prompt})

    return responce
