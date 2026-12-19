FROM rust:1-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml ./
COPY src ./src
COPY templates ./templates

RUN cargo build --release

FROM rust:1-slim AS test
WORKDIR /build
COPY Cargo.toml ./
COPY src ./src
COPY templates ./templates
CMD ["cargo", "test", "--", "--nocapture"]

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /build/target/release/fpd-risk-gateway /app/fpd-risk-gateway
COPY templates /app/templates

ENV PORT=8080 \
    INFERENCE_URL=http://ml-inference:8001 \
    ARTIFACTS_DIR=/app/artifacts

EXPOSE 8080

CMD ["/app/fpd-risk-gateway"]
