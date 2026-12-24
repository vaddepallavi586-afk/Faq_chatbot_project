from faq_chatbot import FAQChatbot

# Create chatbot object
bot = FAQChatbot()

print("\n================================")
print("     STUDENT FAQ CHATBOT")
print("================================")
print("Welcome! Ask me your questions.")
print("Type 'exit' to stop the chatbot.")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Bot: Thank you! Have a nice day.")
        break

    answer = bot.get_answer(question)

    print("Bot:", answer)