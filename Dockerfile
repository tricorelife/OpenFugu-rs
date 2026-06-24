# OpenFugu fugu-serve — multi-stage build.
# Build context is this `rust/` workspace directory:
#   docker build -t openfugu-serve -f rust/Dockerfile rust
#
# Security/ops notes:
#   * Runs as a NON-ROOT user.
#   * This image sets FUGU_SERVE_BIND=0.0.0.0 (a container must bind all interfaces
#     to be reachable via published ports) — so expose it ONLY behind a TLS-
#     terminating reverse proxy / ingress; the server speaks plaintext HTTP by design.
#   * Set FUGU_SERVE_API_KEY to require an inbound bearer token on /v1/*. The server
#     REFUSES TO START on a non-loopback bind without it (pass --allow-insecure to
#     override), so an exposed container fails fast instead of serving open /v1/*.
#   * Honors SIGTERM for graceful shutdown (what `docker stop` / k8s send).
#   * Real routing needs model weights mounted at runtime (e.g. -v $PWD/artifacts:/artifacts
#     then --model /artifacts/qwen3-0.6b). With no --model/--slot-models it serves the mock pool.

# ---- builder ----------------------------------------------------------------
FROM rust:1-bookworm AS builder
WORKDIR /build
# cache deps first
COPY Cargo.toml Cargo.lock* ./
COPY crates ./crates
RUN cargo build --release --bin fugu-serve

# ---- runtime ----------------------------------------------------------------
FROM debian:bookworm-slim AS runtime
# ca-certificates for outbound HTTPS to upstream providers; curl for HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home fugu
COPY --from=builder /build/target/release/fugu-serve /usr/local/bin/fugu-serve
USER 10001
ENV FUGU_SERVE_BIND=0.0.0.0
EXPOSE 8088
# liveness probe hits the unauthenticated /health
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8088/health || exit 1
ENTRYPOINT ["fugu-serve"]
CMD ["--port", "8088"]
