"""HTTP client connecting the Streamlit frontend strictly to the FastAPI backend."""

from __future__ import annotations

from typing import Any

import requests

from src.core.logging import get_logger
from src.ui.theme import sanitize_error_message

logger = get_logger("ui.api_client")


class BackendApiError(RuntimeError):
    """Structured error surfaced when an API request fails, carrying a safe UI message."""

    def __init__(
        self,
        message: str,
        *,
        user_message: str | None = None,
        status_code: int | None = None,
        code: str = "BACKEND_ERROR",
        details: Any = None,
    ) -> None:
        safe_message = user_message or sanitize_error_message(message)
        super().__init__(safe_message)
        self.message = safe_message
        self.user_message = safe_message
        self.status_code = status_code
        self.code = code
        self.details = details


class BackendApiClient:
    """Clean wrapper around the REST endpoints configured internally by `api_base_url`."""

    def __init__(self, base_url: str, *, timeout_sec: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def _url(self, path: str) -> str:
        rel = path if path.startswith("/") else f"/{path}"
        return f"{self.base_url}{rel}"

    def _friendly_http_error(self, status_code: int, raw_message: str, code: str) -> str:
        if status_code == 404 or code == "NOT_FOUND":
            return "The requested item or resource could not be found."
        if status_code == 409 or code == "CONFLICT":
            if "report not yet available" in raw_message.lower():
                return "A summary report is only available once dataset generation completes or is cancelled safely."
            return sanitize_error_message(
                raw_message,
                fallback="This operation cannot be performed in the current state.",
            )
        if status_code == 503 or code == "SERVICE_UNAVAILABLE":
            return "The requested simulation mode is not available in the current environment."
        if status_code >= 500:
            return "An internal processing error occurred. Please try again or review your inputs."
        return sanitize_error_message(raw_message)

    def _handle_response(self, response: requests.Response) -> Any:
        try:
            payload = response.json()
        except ValueError:
            payload = {"raw_text": response.text}

        if response.ok:
            return payload

        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            err = payload["error"]
            raw_msg = str(err.get("message") or response.reason or "Request failed")
            code = str(err.get("code") or "HTTP_ERROR")
            logger.warning("API error (%s, code=%s): %s", response.status_code, code, raw_msg)
            raise BackendApiError(
                raw_msg,
                user_message=self._friendly_http_error(response.status_code, raw_msg, code),
                status_code=response.status_code,
                code=code,
                details=err.get("details"),
            )

        detail = payload.get("detail") if isinstance(payload, dict) else response.text
        raw_detail = str(detail or response.reason or "Request failed")
        logger.warning("HTTP %s error: %s", response.status_code, raw_detail)
        raise BackendApiError(
            raw_detail,
            user_message=self._friendly_http_error(response.status_code, raw_detail, "HTTP_ERROR"),
            status_code=response.status_code,
        )

    def get(self, path: str, *, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        try:
            resp = requests.get(
                self._url(path),
                params=params,
                timeout=timeout or self.timeout_sec,
            )
        except requests.RequestException as exc:
            logger.warning("GET %s failed: %s", path, exc)
            raise BackendApiError(
                "Analysis service unreachable.",
                user_message=(
                    "Analysis service is temporarily unavailable. "
                    "Please make sure the application server is running and try again."
                ),
            ) from exc
        return self._handle_response(resp)

    def post(
        self,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        try:
            resp = requests.post(
                self._url(path),
                json=json_body,
                timeout=timeout or self.timeout_sec,
            )
        except requests.RequestException as exc:
            logger.warning("POST %s failed: %s", path, exc)
            raise BackendApiError(
                "Analysis service unreachable.",
                user_message=(
                    "Analysis service is temporarily unavailable. "
                    "Please make sure the application server is running and try again."
                ),
            ) from exc
        return self._handle_response(resp)

    def get_bytes(self, path: str, *, timeout: float | None = None) -> bytes:
        try:
            resp = requests.get(self._url(path), timeout=timeout or self.timeout_sec)
        except requests.RequestException as exc:
            logger.warning("GET bytes %s failed: %s", path, exc)
            raise BackendApiError(
                "Analysis service unreachable.",
                user_message=(
                    "Analysis service is temporarily unavailable. "
                    "Please make sure the application server is running and try again."
                ),
            ) from exc
        if not resp.ok:
            self._handle_response(resp)
        return resp.content

    # --- System & Config ---
    def system_info(self) -> dict[str, Any]:
        return self.get("/api/v1/system/info", timeout=3.0)

    def list_cables(self) -> list[dict[str, Any]]:
        return self.get("/api/v1/cables", timeout=5.0)

    def create_cable(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/cables", json_body=payload, timeout=10.0)

    # --- Generation ---
    def create_generation_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/generation/jobs", json_body=payload)

    def list_generation_jobs(self) -> list[dict[str, Any]]:
        return self.get("/api/v1/generation/jobs", timeout=5.0)

    def get_generation_status(self, job_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/generation/jobs/{job_id}", timeout=5.0)

    def get_generation_report(self, job_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/generation/jobs/{job_id}/report", timeout=10.0)

    def cancel_generation_job(self, job_id: str) -> dict[str, Any]:
        return self.post(f"/api/v1/generation/jobs/{job_id}/cancel", json_body={})

    def resume_generation_job(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post(f"/api/v1/generation/jobs/{job_id}/resume", json_body=payload)

    # --- Simulation ---
    def submit_simulation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/simulation/submit", json_body=payload)

    def list_simulations(self, limit: int = 30) -> list[dict[str, Any]]:
        return self.get("/api/v1/simulation/runs", params={"limit": limit}, timeout=5.0)

    def get_simulation_status(self, simulation_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/simulation/{simulation_id}/status", timeout=5.0)

    def get_simulation_results(self, simulation_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/simulation/{simulation_id}/results", timeout=20.0)

    # --- Dataset ---
    def list_datasets(self) -> dict[str, Any]:
        return self.get("/api/v1/datasets", timeout=5.0)

    def get_dataset_info(self, identifier: str) -> dict[str, Any]:
        return self.get(f"/api/v1/datasets/{identifier}", timeout=10.0)

    def get_dataset_statistics(self, identifier: str) -> dict[str, Any]:
        return self.get(f"/api/v1/datasets/{identifier}/statistics", timeout=30.0)

    def validate_dataset(self, identifier: str) -> dict[str, Any]:
        return self.post(f"/api/v1/datasets/{identifier}/validate", json_body={})

    def export_dataset(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/datasets/export", json_body=payload)

    def run_preprocessing(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/preprocessing/run", json_body=payload)

    # --- Training ---
    def start_training(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/training/start", json_body=payload)

    def list_training_jobs(self) -> list[dict[str, Any]]:
        return self.get("/api/v1/training/jobs", timeout=5.0)

    def get_training_status(self, job_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/training/jobs/{job_id}", timeout=5.0)

    def cancel_training(self, job_id: str) -> dict[str, Any]:
        return self.post(f"/api/v1/training/jobs/{job_id}/cancel", json_body={})

    def get_training_history(self, job_id_or_experiment: str) -> dict[str, Any]:
        return self.get(f"/api/v1/training/jobs/{job_id_or_experiment}/history", timeout=10.0)

    def list_checkpoints(self) -> dict[str, Any]:
        return self.get("/api/v1/training/checkpoints", timeout=5.0)

    # --- Evaluation ---
    def list_experiments(self) -> dict[str, Any]:
        return self.get("/api/v1/evaluation/experiments", timeout=5.0)

    def get_evaluation_metrics(self, experiment_name: str) -> dict[str, Any]:
        return self.get(f"/api/v1/evaluation/metrics/{experiment_name}", timeout=10.0)

    def get_confusion_matrices(self, experiment_name: str) -> dict[str, Any]:
        return self.get(f"/api/v1/evaluation/confusion-matrices/{experiment_name}", timeout=10.0)

    def list_comparison_reports(self) -> list[dict[str, Any]]:
        return self.get("/api/v1/evaluation/reports", timeout=5.0)

    def get_comparison_report(self, comparison_name: str) -> dict[str, Any]:
        return self.get(f"/api/v1/evaluation/reports/{comparison_name}", timeout=10.0)

    def run_comparison(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/evaluation/compare", json_body=payload, timeout=300.0)

    # --- Prediction ---
    def predict_fault(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/prediction/predict", json_body=payload, timeout=30.0)

    def list_prediction_history(self, limit: int = 30) -> list[dict[str, Any]]:
        return self.get("/api/v1/prediction/history", params={"limit": limit}, timeout=5.0)
