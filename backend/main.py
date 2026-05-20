import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models.ml_models import registry
from controllers.image_controller import router

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title="Fashion Segmentation & Inpainting API",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Load all ML models once at startup
    @app.on_event("startup")
    def _startup():
        registry.load_all()

    # Mount routes
    app.include_router(router)

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
