import os
from dotenv import load_dotenv

load_dotenv()

POLZA_API_KEY = os.environ["POLZA_API_KEY"]
BASE_URL = "https://polza.ai/api/v1"
MODEL = "gpt-4o-mini"

FAITHFULNESS_THRESHOLD = 0.7
ANSWER_RELEVANCY_THRESHOLD = 0.7
CONTEXT_RECALL_THRESHOLD = 0.7