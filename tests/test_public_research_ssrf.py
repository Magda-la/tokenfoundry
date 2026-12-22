"""TDD security tests for DNS-rebinding IP pinning and URL hygiene in tf_public_research."""

from __future__ import annotations

import hashlib
import io
import socket
import ssl
import unittest
from unittest.mock import patch

from tf_public_research import (
    assert_public_dns_target,
    safe_http_get_json,
    validate_public_url,
)
from tf_research import ResearchUnavailableError


class _FakeTLSSocket:
    """In-memory socket returning a fixed HTTP/1.1 JSON response while recording raw bytes sent."""

    def __init__(self, body: bytes) -> None:
        self.sent = bytearray()
        self.closed = False
        self._resp = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
            + body
        )

    def sendall(self, data: bytes) -> None:
        self.sent.extend(data)

    def send(self, data: bytes) -> int:
        self.sent.extend(data)
        return len(data)

    def makefile(self, mode: str = "rb", buffering: int = -1):
        return io.BytesIO(self._resp)

    def close(self) -> None:
        self.closed = True


class PublicResearchSSRFHardeningTests(unittest.TestCase):
    def test_https_connect_pins_validated_ip_and_preserves_sni_and_host_header(self) -> None:
        body = b'{"provider_id":"demo","results":[]}'
        expected_sha = hashlib.sha256(body).hexdigest()
        validated = validate_public_url(
            "https://data.authority.example/v1/series/test.json",
            allowed_origins=frozenset({"data.authority.example"}),
            allowed_path_prefixes=("/v1/series/",),
        )

        resolver_calls: list[tuple[str, int]] = []

        def fake_resolver(host: str, port: int):
            resolver_calls.append((host, port))
            if len(resolver_calls) > 1:
                raise AssertionError("Second DNS lookup occurred during HTTPS connect")
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

        connect_targets: list[tuple[str, int]] = []
        sni_hosts: list[str | None] = []
        fake_tls = _FakeTLSSocket(body)

        def fake_create_connection(address, timeout=None, source_address=None):
            connect_targets.append((str(address[0]), int(address[1])))
            return object()

        def fake_wrap_socket(self_ctx, sock, *, server_hostname=None, **kwargs):
            sni_hosts.append(server_hostname)
            return fake_tls

        with (
            patch("tf_public_research.socket.create_connection", side_effect=fake_create_connection),
            patch.object(ssl.SSLContext, "wrap_socket", autospec=True, side_effect=fake_wrap_socket),
        ):
            doc, raw_sha = safe_http_get_json(validated, resolver=fake_resolver)

        self.assertEqual(doc, {"provider_id": "demo", "results": []})
        self.assertEqual(raw_sha, expected_sha)
        self.assertEqual(resolver_calls, [("data.authority.example", 443)])
        self.assertEqual(connect_targets, [("93.184.216.34", 443)])
        self.assertEqual(sni_hosts, ["data.authority.example"])
        self.assertIn(b"Host: data.authority.example\r\n", bytes(fake_tls.sent))

    def test_https_connect_with_custom_port_preserves_host_header_and_pinned_port(self) -> None:
        body = b'{"ok":true}'
        validated = validate_public_url(
            "https://data.authority.example:8443/v1/series/test.json",
            allowed_origins=frozenset({"data.authority.example:8443"}),
            allowed_path_prefixes=("/v1/series/",),
        )
        connect_targets: list[tuple[str, int]] = []
        sni_hosts: list[str | None] = []
        fake_tls = _FakeTLSSocket(body)

        def fake_resolver(host: str, port: int):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

        def fake_create_connection(address, timeout=None, source_address=None):
            connect_targets.append((str(address[0]), int(address[1])))
            return object()

        def fake_wrap_socket(self_ctx, sock, *, server_hostname=None, **kwargs):
            sni_hosts.append(server_hostname)
            return fake_tls

        with (
            patch("tf_public_research.socket.create_connection", side_effect=fake_create_connection),
            patch.object(ssl.SSLContext, "wrap_socket", autospec=True, side_effect=fake_wrap_socket),
        ):
            doc, _ = safe_http_get_json(validated, resolver=fake_resolver)

        self.assertEqual(doc, {"ok": True})
        self.assertEqual(connect_targets, [("93.184.216.34", 8443)])
        self.assertEqual(sni_hosts, ["data.authority.example"])
        self.assertIn(b"Host: data.authority.example:8443\r\n", bytes(fake_tls.sent))

    def test_https_connect_falls_back_across_pinned_ips_without_re_resolving_dns(self) -> None:
        body = b'{"status":"ok"}'
        validated = validate_public_url(
            "https://data.authority.example/v1/series/test.json",
            allowed_origins=frozenset({"data.authority.example"}),
            allowed_path_prefixes=("/v1/series/",),
        )
        resolver_calls = 0

        def fake_resolver(host: str, port: int):
            nonlocal resolver_calls
            resolver_calls += 1
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800:220:1:248:1893:25c8:1946", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            ]

        connect_targets: list[tuple[str, int]] = []
        fake_tls = _FakeTLSSocket(body)

        def fake_create_connection(address, timeout=None, source_address=None):
            connect_targets.append((str(address[0]), int(address[1])))
            if len(connect_targets) == 1:
                raise OSError("IPv6 unreachable")
            return object()

        with (
            patch("tf_public_research.socket.create_connection", side_effect=fake_create_connection),
            patch.object(ssl.SSLContext, "wrap_socket", autospec=True, return_value=fake_tls),
        ):
            doc, _ = safe_http_get_json(validated, resolver=fake_resolver)

        self.assertEqual(doc, {"status": "ok"})
        self.assertEqual(resolver_calls, 1)
        self.assertEqual(
            connect_targets,
            [
                ("2606:2800:220:1:248:1893:25c8:1946", 443),
                ("93.184.216.34", 443),
            ],
        )

    def test_assert_public_dns_target_rejects_non_public_and_embedded_ipv6_targets(self) -> None:
        blocked_ips = [
            "127.0.0.1",
            "10.0.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "192.0.2.1",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
            "2002:7f00:0001::1",
            "2002:0a00:0001::1",
            "2001:0000:4136:e378:8000:63bf:80ff:fffe",  # Teredo embedding 127.0.0.1
        ]
        for ip in blocked_ips:
            with self.subTest(ip=ip), self.assertRaises(ResearchUnavailableError):
                assert_public_dns_target(
                    "data.authority.example",
                    443,
                    resolver=lambda _h, _p, _ip=ip: [(socket.AF_INET6 if ":" in _ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (_ip, 443))],
                )

        # Public IPv4 and IPv6 remain accepted
        self.assertEqual(
            assert_public_dns_target(
                "data.authority.example",
                443,
                resolver=lambda _h, _p: [
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800:220:1:248:1893:25c8:1946", 443)),
                ],
            ),
            ("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"),
        )

    def test_validate_public_url_rejects_encoded_separators_dot_segments_and_double_slashes(self) -> None:
        bad_urls = [
            "https://data.authority.example/v1/series/./secret.json",
            "https://data.authority.example/v1/series//secret.json",
            "https://data.authority.example/v1/series/a%2fb.json",
            "https://data.authority.example/v1/series/a%2Fb.json",
            "https://data.authority.example/v1/series/a%5cb.json",
            "https://data.authority.example/v1/series/a%5Cb.json",
            "https://data.authority.example/v1/series/a%00b.json",
            "https://data.authority.example/v1/series/%2e%2e/secret.json",
        ]
        for url in bad_urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_public_url(
                    url,
                    allowed_origins=frozenset({"data.authority.example"}),
                    allowed_path_prefixes=("/v1/series/",),
                )


if __name__ == "__main__":
    unittest.main()
