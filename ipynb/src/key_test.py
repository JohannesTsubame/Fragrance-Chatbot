import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("API_KEY")

client = OpenAI(
  api_key=API_KEY
)

def chat(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        store=True,
        messages=[{"role" : "user", 
                "content" : prompt}]
    )

    return response.choices[0].message.content.strip()

if __name__ == "__main__":
    try:
        while True:
            user_input = input("> ")
            if user_input.lower() in ["exit", "quit", "bye"]:
                break

            response = chat(user_input)
            print("< ", response)
    except KeyboardInterrupt:
        print("\nCONNECTION TERMINATED")
