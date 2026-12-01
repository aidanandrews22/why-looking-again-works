"""aidan_vision — ROI-based visual reasoning agent.

Usage:
    from aidan_vision import oas, OASConfig

    # Default: GPT-5.4 agent + OpenRouter VLM
    answer = oas("image.png", "What color is the bike?")

    # Local Qwen VLM + local Gemma agent (served via OpenAI-compatible endpoint)
    cfg = OASConfig(
        agent_model="gemma-4-31b-it",
        agent_base_url="http://localhost:1234/v1",
        vlm_backend="local",
    )
    answer = oas("image.png", "What color is the bike?", config=cfg)
"""

import socket

# Force IPv4 on hosts where IPv6 is unrouted.
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    results = _orig_getaddrinfo(host, port, family, type, proto, flags)
    ipv4 = [r for r in results if r[0] == socket.AF_INET]
    return ipv4 if ipv4 else results


socket.getaddrinfo = _ipv4_getaddrinfo

from .config import OASConfig


def oas(*args, **kwargs):
    """Run OAS while keeping optional client dependencies lazy at package import."""
    from .agent import run_oas

    return run_oas(*args, **kwargs)

__all__ = ["OASConfig", "oas"]
