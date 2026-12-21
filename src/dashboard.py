
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_FILE = PROJECT_ROOT / "static" / "index.html"


@router.get("/ui", include_in_schema=False)
async def recommendation_dashboard():
    if not DASHBOARD_FILE.exists():
        return {
            "error": "Dashboard HTML file not found",
            "expected_path": str(DASHBOARD_FILE)
        }

    return FileResponse(DASHBOARD_FILE)
