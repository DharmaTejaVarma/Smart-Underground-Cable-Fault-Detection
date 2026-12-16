"""Cable profile management endpoints backed by SQLite repositories."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status

from src.api.dependencies import get_cable_repository
from src.db.repositories import CableProfileRepository
from src.db.schemas import CableProfileCreate, CableProfileRead, CableProfileUpdate

router = APIRouter(prefix="/api/v1/cables", tags=["Cable Profiles"])


@router.get(
    "",
    response_model=list[CableProfileRead],
    summary="List Cable Profiles",
)
def list_cables(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    active_only: bool = Query(default=False),
    repo: CableProfileRepository = Depends(get_cable_repository),
) -> list[CableProfileRead]:
    """List registered underground cable profiles."""
    if active_only:
        records = repo.list_active()
    else:
        records = repo.list_all(offset=offset, limit=limit)
    return [CableProfileRead.model_validate(item) for item in records]


@router.post(
    "",
    response_model=CableProfileRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create Cable Profile",
)
def create_cable(
    payload: CableProfileCreate,
    repo: CableProfileRepository = Depends(get_cable_repository),
) -> CableProfileRead:
    """Create and persist a new underground cable profile."""
    created = repo.create_from_schema(payload)
    return CableProfileRead.model_validate(created)


@router.get(
    "/{cable_id}",
    response_model=CableProfileRead,
    summary="Get Cable Profile",
)
def get_cable(
    cable_id: int,
    repo: CableProfileRepository = Depends(get_cable_repository),
) -> CableProfileRead:
    """Fetch a single cable profile by ID."""
    record = repo.get_or_raise(cable_id)
    return CableProfileRead.model_validate(record)


@router.patch(
    "/{cable_id}",
    response_model=CableProfileRead,
    summary="Update Cable Profile",
)
def update_cable(
    cable_id: int,
    payload: CableProfileUpdate,
    repo: CableProfileRepository = Depends(get_cable_repository),
) -> CableProfileRead:
    """Partially update an existing cable profile."""
    updated = repo.update_from_schema(cable_id, payload)
    return CableProfileRead.model_validate(updated)


@router.delete(
    "/{cable_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Cable Profile",
)
def delete_cable(
    cable_id: int,
    repo: CableProfileRepository = Depends(get_cable_repository),
) -> Response:
    """Delete an underground cable profile."""
    record = repo.get_or_raise(cable_id)
    repo.delete(record)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
