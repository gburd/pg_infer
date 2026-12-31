# Going faster

Almost all the time goes into the gate scan: every feature of every layer,
multiplied with the query.  The ways to speed it up all do less of it.

Compute once and store.  Scores for a fixed model do not change, so a batch job
can fill an ordinary indexed column:

```sql
ALTER TABLE products ADD COLUMN ai_score float8;
UPDATE products SET ai_score = similar_to(name, 'artificial intelligence');
CREATE INDEX ON products (ai_score);
```

Filter before scoring.  `<~>` and `similar_to()` declare a high cost, so
PostgreSQL applies cheaper conditions first, but it cannot invent them.

Batch.  `similar_to_many()` scans the query once instead of once per row, and
on a remote model runs 16 rows at a time.  `describe_many()` does the same for
`describe()`.

Use more cores with `SET infer.parallel_similarity = on`, when few sessions run
at once.

Compare fewer layers with `SET infer.similarity_max_layers = 8`.  Scores change,
so do not mix them with scores from other settings.

Reuse sessions.  Each new one loads the model again.
