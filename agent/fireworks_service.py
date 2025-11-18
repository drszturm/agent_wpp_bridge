import getpass
import logging
import os
from langchain_fireworks import ChatFireworks
from langchain_fireworks import FireworksEmbeddings
from config import settings

# os.environ["FIREWORKS_API_KEY"] = "<KEY>"
logger = logging.getLogger(__name__)

if "FIREWORKS_API_KEY" not in os.environ:
    os.environ["FIREWORKS_API_KEY"] = getpass.getpass("Enter your Fireworks API key: ")


class FireworksService:
    def __init__(self, prompt: str):
        self.prompt = prompt
        self.agent = ChatFireworks(
            model="accounts/fireworks/models/kimi-k2-instruct-0905",  # Model library in: https://app.fireworks.ai/models
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            # other params...
        )  # Fireworks(api_key=settings.KIMI_API_KEY)

    async def chat_completion(
        self,
        messages,
        session_id,
        client_phone,
        stream=False,
        prompt="",
    ):
        try:
            response = self.agent.invoke(
                {
                    "messages": [
                        {
                            "role": message.role,
                            "content": f"<{client_phone}>" + message.content,
                        }
                        for message in messages
                    ]
                },
                {"configurable": {"thread_id": client_phone}},
            )

            return response["messages"][-1].content
        except Exception as e:
            logger.error(f"DeepSeekLCService chat_completion error: {str(e)}")
            return None
            raise
