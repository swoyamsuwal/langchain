# -------------------------------
# Step 1: Import necessary packages
# -------------------------------

from pymongo import MongoClient  # This lets us connect and save messages in MongoDB
from langchain_core.chat_history import BaseChatMessageHistory  # Base class for chat history
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage  # Different types of messages
from langchain_ollama import OllamaLLM  # Connect to Ollama AI model
import datetime  # To save the exact time a message was sent

# -------------------------------
# Step 2: Create a custom chat history class to save messages in MongoDB
# -------------------------------

class MongoDBChatMessageHistory(BaseChatMessageHistory):
    
    def __init__(self, client, db_name, collection_name, session_id):
        # This runs when we create a new object
        # client -> MongoDB connection
        # db_name -> which database to use
        # collection_name -> which table/collection to use
        # session_id -> unique id for this chat session
        self.collection = client[db_name][collection_name]
        self.session_id = session_id

    @property
    def messages(self):
        # This function fetches all messages from MongoDB for this session
        docs = self.collection.find({"session_id": self.session_id}).sort("timestamp", 1)  # Sort by time
        messages = []
        for doc in docs:
            # Convert each MongoDB document into a message object that AI can understand
            if doc["role"] == "system":
                messages.append(SystemMessage(content=doc["content"]))
            elif doc["role"] == "user":
                messages.append(HumanMessage(content=doc["content"]))
            else:
                messages.append(AIMessage(content=doc["content"]))
        return messages

    def add_message(self, role, content):
        # This function saves a message to MongoDB
        # role = "user", "ai", or "system"
        # content = the text of the message
        self.collection.insert_one({
            "session_id": self.session_id,
            "role": role,
            "content": content,
            "timestamp": datetime.datetime.now(datetime.timezone.utc),  # Save current time in UTC
        })

    # These are shortcuts so we don’t have to write role every time
    def add_user_message(self, message):
        self.add_message("user", message)

    def add_ai_message(self, message):
        self.add_message("ai", message)

    def add_system_message(self, message):
        self.add_message("system", message)

    def clear(self):
        # Delete all messages for this session (start fresh)
        self.collection.delete_many({"session_id": self.session_id})

# -------------------------------
# Step 3: Connect to MongoDB
# -------------------------------

MONGO_URI = "mongodb://localhost:27017/"  # MongoDB server address
DB_NAME = "langchain_db"  # Database name
COLLECTION_NAME = "chat_history"  # Table/collection name
SESSION_ID = "user_session_new"  # Unique chat session

print("Connecting to MongoDB...")
mongo_client = MongoClient(MONGO_URI)  # Connect to MongoDB

# Create a chat history object to manage messages
chat_history = MongoDBChatMessageHistory(
    client=mongo_client,
    db_name=DB_NAME,
    collection_name=COLLECTION_NAME,
    session_id=SESSION_ID,
)

# -------------------------------
# Step 4: Connect to Ollama AI model
# -------------------------------

llm = OllamaLLM(model="llama3.2:1b")  # Choose which AI model to use

# Add a system message at the start of a new chat
if not chat_history.messages:
    chat_history.add_system_message(
        "You are a helpful AI assistant. Keep your responses short and simple unless the user asks for details."
    )

print("Chat started! Type 'exit' to quit.")

# -------------------------------
# Step 5: Start chat loop
# -------------------------------

while True:
    # Step 5a: Get user input
    query = input("You: ")
    if query.lower() == "exit":
        chat_history.add_user_message(query)  # Save exit message
        break  # Stop the loop

    # Step 5b: Save user message
    chat_history.add_user_message(query)

    # -------------------------------
    # Step 5c: Prepare chat history as context
    # -------------------------------
    # We separate old messages from the new question so AI knows what happened before
    context = ""
    for msg in chat_history.messages:
        if isinstance(msg, SystemMessage):
            context += f"[System]: {msg.content}\n"
        elif isinstance(msg, HumanMessage):
            context += f"[User]: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            context += f"[AI]: {msg.content}\n"

    # Step 5d: Make final prompt with context + current query
    prompt = context + f"[User]: {query}\n[AI]:"

    # Step 5e: Ask AI for a response
   
    response = llm.invoke(prompt)

    # Step 5f: Save AI response
    chat_history.add_ai_message(response)

    # Step 5g: Print AI response
    print(f"AI: {response}")

# -------------------------------
# Step 6: Print all message history at the end
# -------------------------------
print("----Message History from MongoDB----")
for msg in chat_history.messages:
    print(f"[{msg.__class__.__name__}] {msg.content}")
