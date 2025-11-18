import os
from langchain_fireworks import Fireworks
from langchain_fireworks import FireworksEmbeddings
from config import settings
# os.environ["FIREWORKS_API_KEY"] = "<KEY>"


class FireworksService:
    def __init__(self):
        self.agent = Fireworks(api_key=settings.KIMI_API_KEY)
