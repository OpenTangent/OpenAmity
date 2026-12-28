"""Offline unit tests for src/core/web_markdown.py."""

from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core import web_markdown
from src.core.web_markdown import (
    MAX_RESPONSE_BYTES,
    fetch_page_as_markdown,
    html_to_markdown,
)


def _mock_addrinfo(ip: str, port: int = 443):
    """Build a socket.getaddrinfo-compatible return value for *ip*."""
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    return [(family, socket.SOCK_STREAM, 6, "", sockaddr)]


def _make_response(
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    content: bytes = b"",
    url: str = "https://example.com/page",
    encoding: str | None = "utf-8",
    chunks: list[bytes] | None = None,
):
    """Create a mock HTTP response compatible with primp and requests."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {"content-type": "text/html; charset=utf-8"}
    resp.content = content
    resp.url = url
    resp.encoding = encoding
    if chunks is not None:
        resp.iter_bytes.return_value = iter(chunks)
        resp.iter_content.return_value = iter(chunks)
    else:
        resp.iter_bytes.return_value = iter([content]) if content else iter([])
        resp.iter_content.return_value = iter([content]) if content else iter([])
    return resp


@pytest.fixture
def public_dns(monkeypatch):
    """Mock socket.getaddrinfo to always resolve to a public IP (93.184.216.34)."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: _mock_addrinfo("93.184.216.34", port or 443),
    )


class TestUrlAndSsrfValidation:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "https:///no-host",
            "http://localhost/admin",
            "https://sub.localhost/api",
        ],
    )
    def test_rejects_invalid_scheme_or_localhost(self, bad_url):
        result = fetch_page_as_markdown(bad_url)
        assert result.startswith("Error:")

    @pytest.mark.parametrize(
        "private_ip",
        [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.4",
            "192.168.1.50",
            "169.254.169.254",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "::ffff:127.0.0.1",
        ],
    )
    def test_rejects_private_and_loopback_resolved_ips(self, monkeypatch, private_ip):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *args, **kwargs: _mock_addrinfo(private_ip, port or 80),
        )
        result = fetch_page_as_markdown("https://evil.example.com/secret")
        assert result.startswith("Error:")
        assert "SSRF" in result

    def test_rejects_redirect_to_private_ip(self, monkeypatch):
        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "public.example.com":
                return _mock_addrinfo("93.184.216.34", 443)
            return _mock_addrinfo("127.0.0.1", 80)

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
        resp = _make_response(
            status_code=200,
            url="http://internal.example.com/admin",
            content=b"<html><body>secret</body></html>",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://public.example.com/go")

        assert result.startswith("Error:")
        assert "SSRF" in result


class TestGitHubFastPaths:
    def test_github_blob_python_fenced_and_backtick_safe(self, public_dns):
        py_code = 'def greet():\n    return """```hello```"""\n'
        resp = _make_response(
            headers={"content-type": "text/plain; charset=utf-8"},
            content=py_code.encode("utf-8"),
            url="https://raw.githubusercontent.com/octo/repo/main/app.py",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown(
                "https://github.com/octo/repo/blob/main/app.py"
            )

        fake_client.get.assert_called_once()
        called_url = fake_client.get.call_args[0][0]
        assert called_url == "https://raw.githubusercontent.com/octo/repo/main/app.py"
        assert "Title: octo/repo: app.py" in result
        assert "````python" in result
        assert 'return """```hello```"""' in result

    def test_github_blob_markdown_returns_raw(self, public_dns):
        md_raw = "# Project Docs\n\nWelcome to the guide.\n"
        resp = _make_response(
            headers={"content-type": "text/plain; charset=utf-8"},
            content=md_raw.encode("utf-8"),
            url="https://raw.githubusercontent.com/octo/repo/main/README.md",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown(
                "https://github.com/octo/repo/blob/main/README.md"
            )

        assert "Title: octo/repo: README.md" in result
        assert "# Project Docs" in result
        assert "```" not in result

    def test_github_repo_root_readme_fallback(self, public_dns):
        thin_html = "<html><head><title>octo/repo</title></head><body><div>Thin shell</div></body></html>"
        readme_raw = "# Octo Repo\n\nDetailed README content from HEAD."

        resp_html = _make_response(
            headers={"content-type": "text/html; charset=utf-8"},
            content=thin_html.encode("utf-8"),
            url="https://github.com/octo/repo",
        )
        resp_readme = _make_response(
            headers={"content-type": "text/plain; charset=utf-8"},
            content=readme_raw.encode("utf-8"),
            url="https://raw.githubusercontent.com/octo/repo/HEAD/README.md",
        )
        fake_client = MagicMock()
        fake_client.get.side_effect = [resp_html, resp_readme]

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://github.com/octo/repo")

        assert fake_client.get.call_count == 2
        assert (
            fake_client.get.call_args_list[1][0][0]
            == "https://raw.githubusercontent.com/octo/repo/HEAD/README.md"
        )
        assert "# Octo Repo" in result
        assert "Detailed README content from HEAD." in result


class TestHttpFetchingAndContentTypes:
    def test_native_text_markdown(self, public_dns):
        resp = _make_response(
            headers={"content-type": "text/markdown; charset=utf-8"},
            content=b"# Native Markdown\n\nAlready formatted.",
            url="https://example.com/doc.md",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://example.com/doc.md")

        assert "URL: https://example.com/doc.md" in result
        assert "# Native Markdown" in result
        assert "Already formatted." in result

    def test_application_json_pretty_fenced(self, public_dns):
        resp = _make_response(
            headers={"content-type": "application/json"},
            content=b'{"name":"OpenAmity","version":1}',
            url="https://api.example.com/info",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://api.example.com/info")

        assert "```json" in result
        assert '"name": "OpenAmity"' in result
        assert '"version": 1' in result

    def test_binary_image_rejected_with_download_hint(self, public_dns):
        resp = _make_response(
            headers={"content-type": "image/png"},
            content=b"\x89PNG\r\n",
            url="https://example.com/logo.png",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://example.com/logo.png")

        assert result.startswith("Error:")
        assert "Browser_download_image" in result

    @pytest.mark.parametrize("ctype", ["application/pdf", "application/octet-stream"])
    def test_other_binary_content_types_rejected(self, public_dns, ctype):
        resp = _make_response(
            headers={"content-type": ctype},
            content=b"%PDF-1.4",
            url="https://example.com/file.bin",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://example.com/file.bin")

        assert result.startswith("Error:")
        assert ctype in result

    def test_rejects_oversized_response(self, public_dns):
        resp = _make_response(
            headers={
                "content-type": "text/html",
                "content-length": str(MAX_RESPONSE_BYTES + 1024),
            },
            content=b"",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://example.com/huge.html")

        assert result.startswith("Error:")
        assert "exceeds maximum" in result

    @pytest.mark.parametrize("status_code", [403, 429, 503])
    def test_http_block_status_suggests_browser_navigate(self, public_dns, status_code):
        resp = _make_response(
            status_code=status_code,
            headers={"content-type": "text/html"},
            content=b"Blocked",
            url="https://protected.example.com/",
        )
        fake_client = MagicMock()
        fake_client.get.return_value = resp

        with patch("primp.Client", return_value=fake_client):
            result = fetch_page_as_markdown("https://protected.example.com/")

        assert result.startswith("Error:")
        assert str(status_code) in result
        assert "Browser_navigate" in result

    def test_primp_failure_falls_back_to_requests(self, public_dns):
        resp = _make_response(
            headers={"content-type": "text/plain"},
            content=b"Fallback worked!",
            url="https://example.com/hello.txt",
        )
        with (
            patch("primp.Client", side_effect=RuntimeError("primp unavailable")),
            patch("requests.get", return_value=resp) as mock_req,
        ):
            result = fetch_page_as_markdown("https://example.com/hello.txt")

        mock_req.assert_called_once()
        assert "Fallback worked!" in result


class TestAdaptiveHtmlToMarkdown:
    def test_detects_js_spa_shell(self):
        spa_html = """
        <html>
          <head><title>My App</title></head>
          <body>
            <div id="root"></div>
            <script src="/bundle.js"></script>
          </body>
        </html>
        """
        result = html_to_markdown(spa_html, base_url="https://app.example.com")
        assert result.startswith("Error:")
        assert "Browser_navigate" in result

    def test_detects_cloudflare_challenge(self):
        cf_html = """
        <html>
          <head><title>Just a moment...</title></head>
          <body>
            <div id="cf-wrapper">Enable JavaScript and cookies to continue</div>
          </body>
        </html>
        """
        result = html_to_markdown(cf_html, base_url="https://cf.example.com")
        assert result.startswith("Error:")
        assert "Browser_navigate" in result

    def test_article_extraction_via_trafilatura(self):
        article_html = """
        <html>
          <head>
            <title>Deep Research Notes</title>
            <meta name="author" content="Ada Lovelace" />
            <meta property="article:published_time" content="2026-05-01" />
          </head>
          <body>
            <nav><a href="/home">Home</a> | <a href="/about">About</a></nav>
            <article>
              <h1>Deep Research Notes</h1>
              <p>This is a detailed prose article about symbolic computation and analytical engines.
              It contains enough substantive text for trafilatura to extract cleanly without falling back,
              and it includes a <a href="/engines">reference link</a> plus <strong>important emphasis</strong>.</p>
              <p>Second paragraph continues the discussion with clear structure and meaningful technical context
              about programming architectures and mathematical tables.</p>
            </article>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """
        result = html_to_markdown(
            article_html, base_url="https://blog.example.com/post", mode="article"
        )
        assert "Title: Deep Research Notes" in result
        assert "Author: Ada Lovelace" in result
        assert "Date: 2026-05-01" in result
        assert "symbolic computation" in result
        assert "https://blog.example.com/engines" in result
        assert "Copyright 2026" not in result

    def test_does_not_fabricate_jan1_date_from_copyright_or_filename_year(self):
        landing_html = """
        <html>
          <head><title>Open Amity</title></head>
          <body>
            <main>
              <h1>Build Sovereign Digital Beings</h1>
              <p>Run <code>xdg-open ~/Documents/Audit_Report_2026.pdf</code> to inspect telemetry.</p>
            </main>
            <footer><span>© 2026 OpenTangent • GPLv3</span></footer>
          </body>
        </html>
        """
        result = html_to_markdown(
            landing_html, base_url="https://openamity.com/", mode="article"
        )
        assert "Title: Open Amity" in result
        assert "Date:" not in result

    def test_code_heavy_docs_preserve_indentation_and_language(self):
        docs_html = """
        <html>
          <head><title>Python SDK</title></head>
          <body>
            <nav><a href="/nav">Menu</a></nav>
            <main>
              <h1>Quickstart</h1>
              <p>Install and run:</p>
              <pre><code class="language-python">def hello(name: str) -> str:
    if name:
        return f"Hi {name}"
    return "Hi"</code></pre>
              <p>Another snippet:</p>
              <pre><code class="language-bash">pip install openamity</code></pre>
            </main>
          </body>
        </html>
        """
        result = html_to_markdown(
            docs_html, base_url="https://docs.example.com/quickstart", mode="article"
        )
        assert "```python" in result
        assert "    if name:" in result
        assert '        return f"Hi {name}"' in result
        assert "```bash" in result
        assert "pip install openamity" in result
        assert "Menu" not in result

    def test_gfm_table_conversion(self):
        table_html = """
        <html>
          <head><title>Benchmarks</title></head>
          <body>
            <main>
              <h1>Model Comparison</h1>
              <table>
                <thead>
                  <tr><th>Model</th><th>Latency</th><th>Pass Rate</th></tr>
                </thead>
                <tbody>
                  <tr><td>Alpha</td><td>12ms</td><td>98%</td></tr>
                  <tr><td>Beta</td><td>25ms</td><td>99%</td></tr>
                </tbody>
              </table>
            </main>
          </body>
        </html>
        """
        result = html_to_markdown(
            table_html, base_url="https://example.com/bench", mode="article"
        )
        assert "| Model | Latency | Pass Rate |" in result
        assert "| --- | --- | --- |" in result
        assert "| Alpha | 12ms | 98% |" in result
        assert "| Beta | 25ms | 99% |" in result

    def test_relative_links_images_and_unsafe_uris(self):
        html = """
        <html>
          <head><title>Links</title></head>
          <body>
            <p>Visit <a href="/docs/start">Start</a> or <a href="javascript:void(0)">Skip</a> or <a href="#">Top</a>.</p>
            <p><img src="/assets/diagram.png" alt="Architecture" /> <img src="data:image/png;base64,AAAA" alt="Inline" /></p>
          </body>
        </html>
        """
        result = html_to_markdown(
            html, base_url="https://example.com/guide/intro.html", mode="full"
        )
        assert "[Start](https://example.com/docs/start)" in result
        assert "javascript:" not in result
        assert "](#)" not in result
        assert "![Architecture](https://example.com/assets/diagram.png)" in result
        assert "data:image" not in result

    def test_full_mode_vs_article_mode_and_invalid_mode_fallback(self):
        html = """
        <html>
          <head><title>Layout Test</title></head>
          <body>
            <nav><a href="/menu">Global Navigation</a></nav>
            <article>
              <h1>Main Story</h1>
              <p>This is the primary article body with plenty of words so that semantic selection
              prefers the article element over the surrounding navigation and footer chrome.</p>
            </article>
            <footer>Site Footer Info</footer>
          </body>
        </html>
        """
        article_out = html_to_markdown(
            html, base_url="https://example.com/story", mode="article"
        )
        full_out = html_to_markdown(
            html, base_url="https://example.com/story", mode="FULL"
        )
        invalid_out = html_to_markdown(
            html, base_url="https://example.com/story", mode="unknown_mode"
        )

        assert "Global Navigation" not in article_out
        assert "Site Footer Info" not in article_out
        assert "Global Navigation" in full_out
        assert "Site Footer Info" in full_out
        assert invalid_out == article_out

    def test_max_chars_truncation_notice(self):
        paragraphs = "\n".join(
            f"<p>Paragraph {i}: " + ("word " * 20) + "</p>" for i in range(15)
        )
        html = f"<html><head><title>Long</title></head><body>{paragraphs}</body></html>"
        result = html_to_markdown(
            html, base_url="https://example.com/long", mode="full", max_chars=300
        )
        assert "[Truncated: showing " in result
        assert " of " in result
        assert "Increase max_chars or use Browser_navigate for interactive inspection." in result
        assert "mode='article'" not in result

    def test_skips_empty_svg_anchor_links_in_headings(self):
        html = """
        <html>
          <head><title>Repo Docs</title></head>
          <body>
            <main>
              <h2>
                <a class="anchor" href="#getting-started" aria-hidden="true">
                  <svg viewBox="0 0 16 16"><path d="M0 0"></path></svg>
                </a>
                Getting Started
              </h2>
              <p>Read the <a href="/guide"><svg><circle/></svg></a> guide.</p>
            </main>
          </body>
        </html>
        """
        result = html_to_markdown(
            html, base_url="https://github.com/octo/repo", mode="article"
        )
        assert "## Getting Started" in result
        assert "https://github.com/octo/repo#getting-started" not in result
        assert "https://github.com/octo/repo/guide" not in result

    def test_block_and_br_boundaries_insert_clean_space(self):
        html = """
        <html>
          <head><title>Boundaries</title></head>
          <body>
            <main>
              <h1>Build With<br><span>Sovereign</span></h1>
              <h2><div>Alpha</div><div>Beta</div></h2>
              <table>
                <thead>
                  <tr><th><div>Col</div><div>One</div></th><th>Col<br>Two</th></tr>
                </thead>
                <tbody>
                  <tr><td><div>First</div><div>Line</div></td><td><p>Second</p><p>Cell</p></td></tr>
                </tbody>
              </table>
            </main>
          </body>
        </html>
        """
        result = html_to_markdown(
            html, base_url="https://example.com/bounds", mode="article"
        )
        assert "# Build With Sovereign" in result
        assert "## Alpha Beta" in result
        assert "| Col One | Col Two |" in result
        assert "| First Line | Second Cell |" in result

    def test_tailwind_block_class_on_inline_tags_prevents_word_concatenation(self):
        html = """
        <html><head><title>Tailwind Block Test</title></head><body><article>
          <h1>
            <span class="block text-white">Build and Collaborate With</span><span class="block text-sky-400">Sovereign Digital Beings</span>
          </h1>
          <table>
            <thead><tr><th>Col A</th><th>Col B</th></tr></thead>
            <tbody><tr>
              <td><span class="block">First</span><span class="block">Line</span></td>
              <td><span class="inline-block">Inline</span><span class="block-item">Token</span></td>
            </tr></tbody>
          </table>
        </article></body></html>
        """
        result = html_to_markdown(html, mode="full")
        assert "# Build and Collaborate With Sovereign Digital Beings" in result
        assert "WithSovereign" not in result
        assert "| First Line | InlineToken |" in result
