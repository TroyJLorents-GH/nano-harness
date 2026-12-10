import pytest

pytest.importorskip("harbor")

from eval.tb_agent import _usage_from_log  # noqa: E402


def test_usage_from_log_reads_last_stats_line():
    # Harbor's trial record carries token counts only if the agent reports
    # them. The per-step stats line is the source that survives an external
    # kill (the final "stop:" summary never prints on a killed run).
    log = ("iter=1 in=100 out=20 cache=0 t=3.1s\n"
           "noise\r\n"
           "iter=2 in=250 out=30 cache=80 fb=1 t=7.9s\n"
           "[tool output that says iter=9 in=1 out=1 cache=1]\n")
    assert _usage_from_log(log) == (250, 30, 80)


def test_usage_from_log_without_stats_is_none():
    assert _usage_from_log("setup error: boom\n") is None


def test_ensure_curl_retries_apt_instead_of_failing_the_trial():
    # A mirror blip during `apt-get install curl` failed a trial at second 18
    # with NonZeroAgentExitCode - before nano ever ran. The apt branch must
    # retry whole attempts and per-fetch, and must not let one bad `update`
    # abort the chain.
    from eval.tb_agent import _ENSURE_DOWNLOADER as _ENSURE_CURL
    apt = _ENSURE_CURL.split("apk add")[0]
    assert "for i in 1 2 3" in apt
    assert "Acquire::Retries=3" in apt
    assert "&& break" in apt
    # `update` failures are tolerated (no `&&` gating install on update).
    assert "apt-get update -o Acquire::Retries=3 >/dev/null 2>&1;" in apt
    # Other package managers still reachable if apt is absent.
    assert "apk add" in _ENSURE_CURL and "dnf install" in _ENSURE_CURL


def test_existing_wget_skips_the_package_manager_entirely():
    # qemu-startup / qemu-alpine-ssh are Debian bullseye images that ship
    # wget but not curl, and bullseye-security now 404s on a curl dependency
    # (libnghttp2-14). Retrying a 404 cannot help. The uv installer accepts
    # wget, so an image that already has either downloader must never touch
    # apt at all.
    from eval.tb_agent import _ENSURE_DOWNLOADER
    head = _ENSURE_DOWNLOADER.split("{")[0]
    assert "command -v curl" in head and "command -v wget" in head


def test_uv_install_uses_wget_when_curl_is_absent():
    from eval.tb_agent import _INSTALL_NANO
    assert "curl -LsSf https://astral.sh/uv/install.sh" in _INSTALL_NANO
    assert "wget -qO- https://astral.sh/uv/install.sh" in _INSTALL_NANO


def test_fallback_model_is_forwarded_into_the_container():
    # Harbor does not propagate host env; a fallback set on the host must
    # reach the agent or the run silently becomes single-model.
    from eval.tb_agent import _FORWARD_ENV
    assert "NANO_FALLBACK_MODEL" in _FORWARD_ENV
    assert "NANO_MAX_TOKENS" in _FORWARD_ENV
