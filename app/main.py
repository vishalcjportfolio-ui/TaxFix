from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import migrate, scheduler
from app.auth import get_current_user
from app.config import settings
from app.database import Base, engine
from app.routers import (
    auth, dashboard, alerts, taxpayers, complaints, investigations, agents,
    notices, audit, review,
)

Base.metadata.create_all(bind=engine)
migrate.run(engine)  # additive column migrations for pre-existing tables


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start the always-on agent scheduler (detection + fraud-review loop).
    scheduler.start(app)
    yield
    scheduler.stop(app)


app = FastAPI(
    title="GST Admin — AI Compliance Monitoring API",
    version="0.2.0",
    description="Detects 12 GST/ITC loopholes: overclaim, Rule 37/37A, §17(5), §16(4), "
                "circular trading, cancelled suppliers and more.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Open
app.include_router(auth.router)

# Protected — require a valid bearer token
protected = [dashboard.router, alerts.router, taxpayers.router, complaints.router,
             investigations.router, agents.router, notices.router, audit.router,
             review.router]
for r in protected:
    app.include_router(r, dependencies=[Depends(get_current_user)])


@app.get("/")
def root():
    return {"status": "ok", "service": "gst-admin-api"}
