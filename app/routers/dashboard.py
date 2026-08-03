from fastapi import APIRouter, Depends

from app.core.auth import require_api_key
from app.core.storage import get_stats
from app.schemas import DashboardStats

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard/stats", response_model=DashboardStats, dependencies=[Depends(require_api_key)])
async def dashboard_stats():
    return DashboardStats(**get_stats())
