FROM golang:1.24.8-bookworm AS builder

WORKDIR /app

ARG MINIO_VERSION=RELEASE.2025-10-15T17-29-55Z

RUN git clone --depth 1 --branch ${MINIO_VERSION} \
    https://github.com/minio/minio.git .

RUN go mod download

RUN CGO_ENABLED=0 go build -o /bin/minio .

FROM debian:bookworm-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /bin/minio /usr/local/bin/minio

WORKDIR /data

EXPOSE 9000 9001

VOLUME ["/data"]

ENTRYPOINT ["minio"]

CMD ["server", "/data", "--console-address", ":9001"]