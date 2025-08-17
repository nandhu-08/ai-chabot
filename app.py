import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

load_dotenv()

def initialize_chatbot():
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama3-70b-8192", 
        temperature=0.1
    )
   
    # Define AI-focused personality
    person = (
        "You are an AI assistant that specializes in answering questions related to Artificial Intelligence. "
        "You provide clear, concise explanations about AI concepts, tools, trends, coding practices, and applications."
    )
    
    prompt_template = PromptTemplate(
        input_variables=["history", "input"],
        template=f"""{person}
        
        Current conversation:
        {{history}}
        
        Human: {{input}}
        Assistant:"""
    )
    
    # Initialize memory
    memory = ConversationBufferMemory()
    
    # Create conversation chain
    conversation = ConversationChain(
        llm=llm,
        memory=memory,
        prompt=prompt_template,
        verbose=False
    )
    
    return conversation

def chat_loop():
    print("Initializing AI Chatbot...")
    conversation = initialize_chatbot()
    
    print("\nWelcome to the AI Chatbot! Ask me anything about Artificial Intelligence.")
    print("Type 'exit' to exit the conversation.\n")
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
            
        response = conversation.predict(input=user_input)
        print(f"\nAssistant: {response}\n")

if __name__ == "__main__":
    chat_loop()
