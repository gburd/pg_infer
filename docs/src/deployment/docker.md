# Docker Deployment

Docker Compose examples for deploying pg_infer with larql-server.

## Remote Topology (Single Server)

A minimal `docker-compose.yml` for the remote topology:

```yaml
services:
  larql-server:
    image: your-registry/larql-server:latest
    # Reachable only from the other containers, because no port is published.
    # To publish it, replace --insecure-public with --api-key.
    command: ["/data/model.vindex", "--host", "0.0.0.0", "--insecure-public"]
    volumes:
      - ./vindexes:/data:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/v1/health"]
      interval: 10s
      timeout: 5s
      retries: 3

  postgres:
    # The stock image lacks libopenblas0; see "pg_infer extension" below.
    build: .
    environment:
      POSTGRES_DB: app
      POSTGRES_PASSWORD: secret
    ports:
      - "5432:5432"
    depends_on:
      larql-server:
        condition: service_healthy
```

After startup:

```sql
CREATE EXTENSION pg_infer;
SELECT infer_create_model_remote('model', 'http://larql-server:8080');
```

## Building the Images

### larql-server Image

```dockerfile
FROM rust:1-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    clang cmake libopenblas-dev protobuf-compiler
RUN git clone --depth 1 https://github.com/chrishayuk/larql /src
WORKDIR /src
RUN cargo build --release -p larql-server

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libopenblas0
COPY --from=builder /src/target/release/larql-server /usr/local/bin/
ENTRYPOINT ["larql-server"]
```

### pg_infer Extension

The extension must be compiled against the exact PostgreSQL version used in the
target image. Use the pgrx Docker workflow:

```dockerfile
FROM postgres:18

RUN apt-get update && apt-get install -y --no-install-recommends libopenblas0

# Files from a release tarball
COPY pg_infer.so /usr/lib/postgresql/18/lib/
COPY pg_infer.control /usr/share/postgresql/18/extension/
COPY pg_infer--0.1.9-alpha.sql /usr/share/postgresql/18/extension/
```

## Health Checks

larql-server exposes a health endpoint suitable for Docker health checks
and orchestrator probes:

- **larql-server**: `GET /v1/health` returns `{"status":"ok"}` with HTTP 200

See [Monitoring](../operations/monitoring.md) for detailed health check configuration.
