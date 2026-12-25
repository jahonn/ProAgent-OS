from fastapi import APIRouter

from proagent_os.api import (
    a2a,
    agents,
    cache,
    dashboard,
    dlp,
    evals,
    event_triggers,
    feedback,
    http_tools,
    kb,
    mcp_server,
    memories,
    metrics,
    monitors,
    ops,
    prompts,
    recommendations,
    schedules,
    sessions,
    skills,
    tasks,
    tenants,
    usage,
    webhooks,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(tenants.router, prefix="/tenants", tags=["tenants"])
api_router.include_router(webhooks.router, prefix="/tenants", tags=["webhooks"])
api_router.include_router(agents.router, prefix="/agents", tags=["agents"])
api_router.include_router(tasks.router, prefix="/tasks", tags=["tasks"])
api_router.include_router(feedback.task_router, prefix="/tasks", tags=["feedback"])
api_router.include_router(schedules.router, prefix="/schedules", tags=["schedules"])
api_router.include_router(prompts.router, prefix="/prompts", tags=["prompts"])
api_router.include_router(dlp.router, prefix="/dlp", tags=["dlp"])
api_router.include_router(cache.router, prefix="/cache", tags=["cache"])
api_router.include_router(feedback.router, prefix="/feedback", tags=["feedback"])
api_router.include_router(evals.router, prefix="/evals", tags=["evals"])
api_router.include_router(sessions.router, prefix="/sessions", tags=["sessions"])
api_router.include_router(kb.router, prefix="/kb", tags=["kb"])
api_router.include_router(memories.router, prefix="/memories", tags=["memories"])
api_router.include_router(skills.router, prefix="/skills", tags=["skills"])
api_router.include_router(monitors.router, prefix="/monitors", tags=["monitors"])
api_router.include_router(recommendations.router, prefix="/recommendations", tags=["recommendations"])
api_router.include_router(metrics.router, prefix="/metrics", tags=["metrics"])
api_router.include_router(usage.router, prefix="/usage", tags=["usage"])
api_router.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
api_router.include_router(a2a.rpc_router, prefix="/a2a", tags=["a2a"])
api_router.include_router(mcp_server.router, prefix="/mcp", tags=["mcp"])
api_router.include_router(http_tools.router, prefix="/tools/http", tags=["http-tools"])
api_router.include_router(event_triggers.router, prefix="/triggers", tags=["event-triggers"])
api_router.include_router(event_triggers.hooks_router, prefix="/hooks", tags=["event-triggers"])
api_router.include_router(ops.router, prefix="/admin/ops", tags=["ops"])
