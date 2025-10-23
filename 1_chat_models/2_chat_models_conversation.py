from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import OllamaLLM

# Choose a LLM model
llm = OllamaLLM(model="llama3.2:1b")

# List to store messages
chat_history = []

# Set a certain role
system_message = SystemMessage(content="You are a helpful AI assistant.")
chat_history.append(system_message)

# Chat Loop
while True:
    query = input("You: ")
    if query.lower() == "exit":
        chat_history.append(HumanMessage(content=query))  # Log "exit" message if needed
        break

    # Add user message
    chat_history.append(HumanMessage(content=query))

    # Get AI response using history
    result = llm.invoke(chat_history)
    responce = result  # Fixed: result is a string, no .content needed

    # Add AI response to history
    chat_history.append(AIMessage(content=responce))

    print(f"AI: {responce}")

# Print final message history
print("----Message History----")
print(chat_history)
