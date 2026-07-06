import os
from dotenv import load_dotenv
import anthropic

# Load environment variables from .env file
load_dotenv(dotenv_path="environment.env")

# Get API key from environment
api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError(
        "ANTHROPIC_API_KEY is missing. Copy environment.env.example to "
        "environment.env and fill in your key."
    )

# Create Claude client
client = anthropic.Anthropic(api_key=api_key)

# API to test prompt
response = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=500,
    messages=[
        {"role": "user", "content": "Explain what an embedding is in simple words."}
    ]
)

# Print the response
print(response.content[0].text)
