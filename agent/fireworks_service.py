import logging
import os
from langchain_fireworks import ChatFireworks
from langchain_fireworks import FireworksEmbeddings
from config import settings

os.environ["FIREWORKS_API_KEY"] = "<KEY>"

logger = logging.getLogger(__name__)


class FireworksService:
    def __init__(self, prompt: str):
        self.llm = ChatFireworks(
            model="kimi-k2-thinking",  # Model library in: https://app.fireworks.ai/models
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )

    async def chat_completion(
        self,
        messages,
        session_id,
        client_phone,
        stream=False,
        prompt="You are a senior software engineer",
    ):
        try:
            response = self.llm.invoke(
                [
                    {
                        "role": message.role,
                        "content": message.content,
                    }
                    for message in messages
                ]
            )

            print("Response content:", response["messages"][-1])
            agent_response = (
                response["messages"][-1].content
                if isinstance(response["messages"][-1].content, str)
                else response["messages"][-1].content[0]["text"]
            )
            logger.info(agent_response)
            return "KIMI" + agent_response
        except Exception as e:
            logger.error(f"FireworksService chat_completion error: {str(e)}")
            return None
