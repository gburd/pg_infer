# Introduction

pg_infer is a PostgreSQL extension that exposes what a transformer language
model has learned as SQL relations, without running inference.

## Quick start

```sql
CREATE EXTENSION pg_infer;

-- A vindex directory under $PGDATA/infer:
SELECT infer_create_model('qwen05b', 'qwen-0.5b.vindex');
SET infer.default_model = 'qwen05b';

SELECT * FROM describe('France');
SELECT similar_to('Paris', 'France');
SELECT * FROM walk('capital cities', top => 20);
```

## Contents

| Chapter | Contents |
|---|---|
| [Architecture](architecture.md) | How a query works, crates, file format |
| [Deployment](deployment/overview.md) | Local, remote, and grid models |
| [Operations](operations/tuning.md) | Settings, monitoring, troubleshooting |
| [Compatibility](compatibility/versioning.md) | Versions, changes, upgrades |
| [Performance](performance/benchmarks.md) | Measurements and how to go faster |
| [Development](development/contributing.md) | Building and testing |
