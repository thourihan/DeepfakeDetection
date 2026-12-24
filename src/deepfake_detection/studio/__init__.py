"""Optional local studio. Import the server only when explicitly requested."""


def create_app(config_path=None, *, download_missing=False, allowed_hosts=()):
    """Create the browser/API adapter without starting a server."""
    from .server import create_app as build

    return build(
        config_path, download_missing=download_missing, allowed_hosts=allowed_hosts
    )


def launch(
    config_path=None,
    *,
    download_missing=False,
    host="127.0.0.1",
    port=8765,
    allowed_hosts=(),
):
    """Start one local studio process with the optional web dependencies."""
    try:
        import uvicorn

        app = create_app(
            config_path,
            download_missing=download_missing,
            allowed_hosts=[*allowed_hosts, host]
            if host not in {"0.0.0.0", "::"}
            else allowed_hosts,
        )
    except ModuleNotFoundError as error:
        if error.name not in {"uvicorn", "fastapi", "starlette"}:
            raise
        raise SystemExit(
            "Install the studio with: python -m pip install '.[ui]'"
        ) from error
    uvicorn.run(app, host=host, port=port, proxy_headers=False, limit_concurrency=8)
