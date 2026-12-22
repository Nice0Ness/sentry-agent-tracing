import os

LLAMA_BASE_URL = os.environ.get("LLAMA_BASE_URL", "http://127.0.0.1:18080/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen2.5-0.5b-instruct")
SENTRY_DSN = os.environ.get(
    "SENTRY_DSN",
    "https://0560642788136e156f2a62a17a92cfcf@o4512638360092672.ingest.us.sentry.io/4512638389714944",
)
ENVIRONMENT = os.environ.get("SENTRY_ENVIRONMENT", "hackathon-demo")
RELEASE = "doc-triage@1.0.0"
