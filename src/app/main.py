from fastapi import FastAPI
from mangum import Mangum
from src.app.routes import router

class AgenticRAGApp:
    def __init__(self):
        self.app = FastAPI(title = "Multi-Agent APP", version = "1.0.0")
        self.app.include_router(router = router, prefix = "/api/v1")

app_instance = AgenticRAGApp()

app = app_instance.app

handler = Mangum(app = app)