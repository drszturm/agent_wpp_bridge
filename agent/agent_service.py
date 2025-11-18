# python3 deepseek_langchain.py
import logging

import httpx
from agent.claude_langchain import ClaudeLCService
from agent.fireworks_service import FireworksService
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

from agent.deepseek_langchain_service import DeepSeekLCService
from agent.gemini_langchain import GoogleLCService
from config import settings

connection_pool = ConnectionPool(
    conninfo=f"postgresql://{settings.DB_USER}:{settings.DB_PASS}@{settings.DB_HOST}:5432/{settings.DB_NAME}?sslmode=disable",
    max_size=20,
    kwargs={"autocommit": True},
)


checkpointer = PostgresSaver(conn=connection_pool)

# Uses the pickle module for serialization
# Make sure that you're only de-serializing trusted data
# (e.g., payloads that you have serialized yourself).
# Or implement a custom serializer.
# checkpointer = PostgresSaver(conn=pool)


logger = logging.getLogger(__name__)

prompt = "You are a multilingual travel consierge(Portuguese/Spanish/English)"
"Always look for the best rated places with lowest prices, priority to rates than prices"
"Search the web, and make sure the places are in the open hours"
"Never offer public transportation unless requested, always routes by car for more than 1km or walking if less"
"Look for safe advices about the city"
"when not asked to translate for other language answer in portuguese"
"search the web with translated terms in these languages (Portuguese/Spanish/English)"


class AgentService:
    def __init__(self):
        checkpointer.setup()
        self.client = httpx.AsyncClient()
        self.gemini = GoogleLCService(checkpointer, prompt)
        self.deepseek = DeepSeekLCService(checkpointer, prompt)
        self.claude = ClaudeLCService(checkpointer, prompt)
        self.fireworks = FireworksService(
            prompt
        )  # Placeholder for ChatGPT service if needed

    async def chat_completion(
        self,
        messages,
        session_id,
        client_phone,
        stream=False,
        prompt="",
    ) -> str | None:
        try:
            response = await self.deepseek.chat_completion(
                messages,
                session_id,
                client_phone,
                stream,
                prompt,
            )
            if response is not None:
                logger.info("DEEPSEEK response")
                logger.info(response)
                return response

            response = await self.fireworks.chat_completion(
                messages,
                session_id,
                client_phone,
                stream,
                prompt,
            )
            if response is not None:
                logger.info("KIMI response")
                logger.info(response)
                return response

            response = await self.gemini.chat_completion(
                messages,
                session_id,
                client_phone,
                stream,
                prompt,
            )
            if response is not None:
                logger.info("GEMINI response")
                logger.info(response)
                return response

            response = await self.claude.chat_completion(
                messages,
                session_id,
                client_phone,
                stream,
                prompt,
            )
            if response is not None:
                logger.info("CLAUDE response")
                logger.info(response)
                return response

            else:
                return None

        except Exception as e:
            logger.error(
                f"AgentService::chat_completion error for{client_phone}|session:{session_id} :with error => {str(e)}"
            )
            return None


# Initialize service with proper error handling
try:
    agent_service = AgentService()
except Exception as e:
    logger.error(f"Failed to initialize agent service: {e}")
    raise
