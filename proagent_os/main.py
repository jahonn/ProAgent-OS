from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from proagent_os import __version__
from proagent_os.api import api_router
from proagent_os.config import get_settings
from proagent_os.db import get_db
from proagent_os.observability import shutdown_observability, trace_http_request
from proagent_os.observability.probes import (
    liveness_payload,
    readiness_payload,
    set_draining,
)
from proagent_os.observability.prometheus import metrics_response, record_http_metrics
from proagent_os.oidc import require_auth_config
from proagent_os.ratelimit import enforce_rate_limit
from proagent_os.services import get_services

WEB_DIR = Path(__file__).parent / "web"
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    set_draining(False)
    get_db()
    get_services()
    settings = get_settings()
    if settings.bg_recovery_enabled:
        try:
            await get_services().background.recover_interrupted()
        except Exception:
            logging.getLogger("proagent").exception(
                "background task recovery failed"
            )
        try:
            get_services().background.start_recovery_loop()
        except Exception:
            logging.getLogger("proagent").exception(
                "background task recovery loop failed to start"
            )
    if settings.scheduler_enabled:
        from proagent_os.proactive.scheduler import start_task_schedule_loop

        start_task_schedule_loop(poll_seconds=settings.scheduler_poll_seconds)
    yield
    set_draining(True)
    try:
        from proagent_os.proactive.scheduler import stop_task_schedule_loop

        await stop_task_schedule_loop()
    except Exception:
        logging.getLogger("proagent").exception("task schedule loop shutdown failed")
    if get_services.cache_info().currsize:
        try:
            await get_services().background.shutdown(timeout_s=10.0)
        except Exception:
            logging.getLogger("proagent").exception("background task runner shutdown failed")
        try:
            router = getattr(get_services(), "llm_router", None)
            closer = getattr(router, "close", None)
            if callable(closer):
                closer()
        except Exception:
            logging.getLogger("proagent").exception("LLM role router close failed")
        try:
            get_services().tools.close()
        except Exception:
            logging.getLogger("proagent").exception("tool registry close failed")
        try:
            from proagent_os.professional.tools.tenant_mcp import close_tenant_mcp_manager

            close_tenant_mcp_manager()
        except Exception:
            logging.getLogger("proagent").exception("tenant MCP session close failed")
        try:
            from proagent_os.harness.webhooks import shutdown_webhooks

            shutdown_webhooks()
        except Exception:
            logging.getLogger("proagent").exception("webhook dispatcher shutdown failed")
    shutdown_observability()


def create_app() -> FastAPI:
    settings = get_settings()
    # oidc without issuer, audience, and client id raises before the app exists.
    require_auth_config(settings)
    app = FastAPI(
        title="ProAgent OS",
        description="Vertical-agnostic Pro-Agent framework (Professional / Proactive / Profitable).",
        version=__version__,
        lifespan=lifespan,
    )

    # /api/v1 includes tenant prompt registry, DLP policy, and task feedback routes.
    app.include_router(api_router)
    from proagent_os.api.a2a import discovery_router as a2a_discovery_router

    # Public A2A Agent Card discovery. Handlers return 404 unless
    # PROAGENT_A2A_ENABLED is true.
    app.include_router(a2a_discovery_router)

    from proagent_os.api.openai_compat import (
        dlp_blocked_to_openai,
        http_exception_to_openai,
        is_openai_compat_path,
        router as openai_compat_router,
    )

    # OpenAI-compatible /v1/models and /v1/chat/completions. Handlers return
    # 404 unless PROAGENT_OPENAI_COMPAT_ENABLED is true.
    app.include_router(openai_compat_router, prefix="/v1", tags=["openai-compat"])

    from proagent_os.harness.dlp import DlpBlockedError

    @app.exception_handler(DlpBlockedError)
    async def _dlp_blocked_handler(request: Request, exc: DlpBlockedError) -> JSONResponse:
        if is_openai_compat_path(request.url.path):
            return dlp_blocked_to_openai(exc)
        return JSONResponse(status_code=400, content=exc.public_detail())

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        if is_openai_compat_path(request.url.path):
            return http_exception_to_openai(exc)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=dict(exc.headers or {}),
        )
    # Last added middleware runs first. Tracing wraps the rate limit so a 429
    # is still a span when OpenTelemetry is enabled. Disabled, this is a no-op
    # and does not import opentelemetry.
    app.middleware("http")(enforce_rate_limit)
    app.middleware("http")(trace_http_request)
    # Last added runs first. Metrics wrap tracing and rate limits so 429s
    # are counted. Disabled, this is a cheap settings check and a no-op.
    app.middleware("http")(record_http_metrics)

    static_dir = WEB_DIR / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/health")
    def health() -> dict:
        body = {
            "status": "ok",
            "version": __version__,
            "llm": settings.llm_provider,
            "auth_mode": settings.auth_mode,
        }
        from proagent_os.llm.fallback import llm_fallback_status
        from proagent_os.llm.router import llm_role_routing_status

        fallback = llm_fallback_status()
        if fallback is not None:
            body["llm_fallback"] = fallback
        routing = llm_role_routing_status()
        if routing is not None:
            body["llm_role_routing"] = routing
        from proagent_os.llm.prompt_cache import prompt_cache_status

        cache_status = prompt_cache_status()
        if cache_status is not None:
            body["prompt_cache"] = cache_status
        return body

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        status_code, body = liveness_payload()
        return JSONResponse(status_code=status_code, content=body)

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        status_code, body = readiness_payload()
        return JSONResponse(status_code=status_code, content=body)

    @app.get("/metrics")
    def prometheus_metrics(request: Request) -> Response:
        return metrics_response(request)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "version": __version__,
                "admin_hint": settings.admin_key[:4] + "…" if settings.admin_key else "",
            },
        )

    return app


app = create_app()
