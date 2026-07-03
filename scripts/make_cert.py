"""Generate a self-signed TLS certificate for the HUD.

Mobile browsers refuse camera/microphone access over plain HTTP, so phone
sensor mode needs HTTPS. This script writes ``certs/jarvis-cert.pem`` and
``certs/jarvis-key.pem`` valid for localhost and every LAN IP of this
machine, then prints the .env lines to add.

Usage:
    pip install cryptography          # one-time
    python scripts/make_cert.py

Your phone will warn about the self-signed certificate the first time —
tap "Advanced → Proceed". For a warning-free setup, put both devices on
Tailscale and use its HTTPS certificates instead.
"""

from __future__ import annotations

import datetime
import ipaddress
import socket
import sys
from pathlib import Path

try:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
except ImportError:
    sys.exit("Please run:  pip install cryptography  — then try again.")


def lan_ips() -> list[str]:
    """Best-effort list of this machine's LAN addresses."""
    ips = {"127.0.0.1"}
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # no traffic actually sent
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ips)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "certs"
    out_dir.mkdir(exist_ok=True)
    cert_path = out_dir / "jarvis-cert.pem"
    key_path = out_dir / "jarvis-key.pem"

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    ips = lan_ips()
    san = [x509.DNSName("localhost")] + [
        x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips
    ]
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Moto-J.A.R.V.I.S.")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    print(f"Certificate written for: localhost, {', '.join(ips)}")
    print("\nAdd these lines to your .env:\n")
    print(f"SSL_CERTFILE={cert_path}")
    print(f"SSL_KEYFILE={key_path}")
    print("\nThen restart the server and open  https://<your-lan-ip>:8720  on the phone.")


if __name__ == "__main__":
    main()
