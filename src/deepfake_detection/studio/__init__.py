"""Optional local studio. Import the server only when explicitly requested."""


def create_app(config_path=None, *, download_missing=False):
    """Create the browser/API adapter without starting a server."""
    from .server import create_app as build

    return build(config_path, download_missing=download_missing)
