#![allow(clippy::type_complexity)]

use pgrx::prelude::*;

pgrx::pg_module_magic!();

mod backend;
mod error;
mod fn_cache;
mod fn_describe;
mod fn_diff;
mod fn_implies;
mod fn_infer;
mod fn_nearest;
mod fn_show;
mod fn_similar;
mod fn_walk;
mod gucs;
mod helpers;
#[allow(dead_code)]
mod interrupt;
mod model_mgmt;
mod registry;
mod relation_classify;
#[allow(dead_code)]
mod tracing_layer;

// Bootstrap the infer schema and model registry table during CREATE EXTENSION.
extension_sql!(
    r#"
    CREATE SCHEMA IF NOT EXISTS infer;

    -- Model registry.  One row per registered model; the row points at
    -- either a local vindex directory (backend = 'local') or a remote
    -- larql-server endpoint (backend = 'remote').
    CREATE TABLE IF NOT EXISTS infer.models (
        model_name    TEXT PRIMARY KEY,
        vindex_path   TEXT NOT NULL,
        source        TEXT NOT NULL,
        extract_level TEXT NOT NULL DEFAULT 'browse',
        num_layers    INT,
        hidden_size   INT,
        vocab_size    INT,
        backend       TEXT NOT NULL DEFAULT 'local',
        server_url    TEXT,
        server_model  TEXT,
        registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    -- Registrations are user data, so pg_dump has to carry them.
    SELECT pg_catalog.pg_extension_config_dump('infer.models', '');
"#,
    name = "bootstrap_schema",
);

/// Extension initialization — called once per backend when the shared library
/// is loaded.  Registers GUC parameters so they are visible before
/// `CREATE EXTENSION` runs.
#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    // SAFETY: called exactly once per backend by PostgreSQL.
    unsafe {
        gucs::init();
    }

    // Initialize tracing subscriber that routes to PostgreSQL elog().
    // The filter respects RUST_LOG env var with a default of "pg_infer=info".
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;

    let filter =
        tracing_subscriber::filter::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            let level = gucs::log_level();
            tracing_subscriber::filter::EnvFilter::new(format!("pg_infer={}", level))
        });

    // Ignore errors from re-initialization (happens during pgrx test harness).
    let _ = tracing_subscriber::registry()
        .with(tracing_layer::PgLogLayer)
        .with(filter)
        .try_init();

    // Log auto-detected UDS socket (informational).
    if let Some(sock) = backend::remote::detect_local_socket() {
        pgrx::log!("pg_infer: auto-detected local larql-server at {}", sock);
    }
}

// ---------------------------------------------------------------------------
// pgrx test framework support
// ---------------------------------------------------------------------------

/// Required by pgrx's `#[pg_test]` macro — provides test setup hooks.
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {
        // No special setup needed.
    }

    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec![]
    }
}

// ---------------------------------------------------------------------------
// pgrx integration tests
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use std::path::{Path, PathBuf};

    use pgrx::prelude::*;

    const WORDS: [&str; 6] = ["France", "Paris", "Berlin", "banana", "capital", "[UNK]"];

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Write a two-layer vindex under the data directory and return its path.
    ///
    /// Embeddings are one-hot, so a word's score for a feature is the gate
    /// row's entry at that word's index, and every expected value below can be
    /// read off `gates`.  Scores stay under 1.0, as on a real small model.
    fn write_vindex(name: &str) -> PathBuf {
        let data_dir = Spi::get_one::<String>("SELECT current_setting('data_directory')")
            .expect("query failed")
            .expect("data_directory is set");
        let dir = Path::new(&data_dir).join("infer").join(name);
        std::fs::create_dir_all(&dir).expect("create vindex dir");

        // Rows are features; columns are France, Paris, Berlin, banana, ...
        let gates: [[f32; 6]; 3] = [
            [0.90, 0.80, 0.10, 0.0, 0.0, 0.0],
            [0.05, 0.00, 0.70, 0.0, 0.0, 0.0],
            [-0.95, 0.00, 0.00, 0.0, 0.0, 0.0],
        ];
        // Each feature's top token, then one coherent secondary token.
        let tokens: [[u32; 2]; 3] = [[1, 4], [2, 4], [3, 4]];

        let mut gate_file = Vec::new();
        let mut down_meta = Vec::new();
        for word in [0x444D_4554u32, 1, 2, 2] {
            down_meta.extend(word.to_le_bytes());
        }
        for _layer in 0..2 {
            gate_file.extend(gates.iter().flat_map(|row| f32_bytes(row)));
            down_meta.extend((gates.len() as u32).to_le_bytes());
            for [top, second] in tokens {
                down_meta.extend(top.to_le_bytes());
                down_meta.extend(0.5f32.to_le_bytes());
                for id in [top, second] {
                    down_meta.extend(id.to_le_bytes());
                    down_meta.extend(1.0f32.to_le_bytes());
                }
            }
        }
        let identity: Vec<f32> = (0..36)
            .map(|i| if i % 7 == 0 { 1.0 } else { 0.0 })
            .collect();
        let vocab: serde_json::Map<String, serde_json::Value> = WORDS
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), i.into()))
            .collect();
        let layer_bytes = gate_file.len() / 2;
        let index = serde_json::json!({
            "version": 2, "model": "test/tiny", "family": "test",
            "num_layers": 2, "hidden_size": 6, "intermediate_size": 3,
            "vocab_size": 6, "embed_scale": 1.0, "dtype": "f32", "down_top_k": 2,
            "layers": [
                {"layer": 0, "num_features": 3, "offset": 0, "length": layer_bytes},
                {"layer": 1, "num_features": 3, "offset": layer_bytes, "length": layer_bytes},
            ],
        });
        let tokenizer = serde_json::json!({
            "version": "1.0", "added_tokens": [],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
        });
        for (file, bytes) in [
            ("gate_vectors.bin", gate_file),
            ("down_meta.bin", down_meta),
            ("embeddings.bin", f32_bytes(&identity)),
            ("index.json", index.to_string().into_bytes()),
            ("tokenizer.json", tokenizer.to_string().into_bytes()),
        ] {
            std::fs::write(dir.join(file), bytes).expect("write vindex file");
        }
        dir
    }

    /// Register a fresh tiny model and make it the session default.
    fn register(name: &str) {
        let dir = write_vindex(name);
        Spi::run(&format!(
            "SELECT infer_create_model('{name}', '{}'); SET infer.default_model = '{name}'",
            dir.display()
        ))
        .expect("register model");
    }

    #[pg_test]
    fn test_describe_with_default_settings() {
        register("describe");
        // France scores 0.90 on Paris and 0.05 on Berlin.  The adaptive
        // threshold keeps the first; a fixed 5.0 used to drop both.
        let targets = Spi::get_one::<String>(
            "SELECT string_agg(target || ' ' || round(gate_score::numeric, 2), ',') \
             FROM describe('France')",
        );
        assert_eq!(targets, Ok(Some("Paris 0.90".into())));
        assert_eq!(
            Spi::get_one::<i64>("SELECT count(*) FROM describe('France', threshold => 0.01)"),
            Ok(Some(2))
        );
        assert_eq!(
            Spi::get_one::<bool>("SELECT 'France' @> 'Paris' AND NOT 'France' @> 'banana'"),
            Ok(Some(true))
        );
    }

    #[pg_test]
    fn test_walk_ranks_by_magnitude() {
        register("walk");
        let hits = Spi::get_one::<String>(
            "SELECT string_agg(concept, ',' ORDER BY abs(gate_score) DESC) \
             FROM walk('France', top => 2) WHERE layer = 1",
        );
        assert_eq!(hits, Ok(Some("banana,Paris".into())));
        assert_eq!(
            Spi::get_one::<String>("SELECT token FROM nearest_to('Berlin', layer => 0, top => 1)"),
            Ok(Some("Berlin".into()))
        );
    }

    #[pg_test(error = "configuration error: top must be at least 1, got 0")]
    fn test_top_zero_is_refused() {
        register("topzero");
        Spi::run("SELECT * FROM walk('France', top => 0)").expect("raises");
    }

    #[pg_test]
    fn test_similarity_operators_agree() {
        register("similar");
        Spi::run(
            "CREATE TABLE places (name text); \
             INSERT INTO places VALUES ('Berlin'), ('banana'), (NULL), ('Paris')",
        )
        .expect("create table");
        // France and Paris share a 0.80 feature, France and Berlin a 0.10 one,
        // and France and banana none.
        let ordered = Spi::get_one::<String>(
            "SELECT string_agg(coalesce(name, 'null'), ',') \
             FROM (SELECT name FROM places ORDER BY name <~> 'France') p",
        );
        assert_eq!(ordered, Ok(Some("Paris,Berlin,banana,null".into())));
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT bool_and(similar_to(name, 'France') IS NOT DISTINCT FROM many) FROM \
                 (SELECT unnest(array_agg(name)) AS name, \
                         unnest(similar_to_many(array_agg(name), 'France')) AS many \
                  FROM places) p",
            ),
            Ok(Some(true))
        );
    }

    #[pg_test]
    fn test_null_inputs_do_not_fail_the_query() {
        register("nulls");
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT similar_to(NULL, 'France') IS NULL AND implies('France', NULL) IS NULL",
            ),
            Ok(Some(true))
        );
        assert_eq!(
            Spi::get_one::<String>(
                "SELECT string_agg(entity || '>' || target, ',') \
                 FROM describe_many(ARRAY[NULL, 'France']) d \
                 WHERE NOT EXISTS (SELECT FROM describe(NULL))",
            ),
            Ok(Some("France>Paris".into()))
        );
        // array_agg() over no rows is NULL.
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT similar_to_many(NULL, 'France') IS NULL \
                    AND similar_to_many(ARRAY['Paris'], NULL) IS NULL \
                    AND NOT EXISTS (SELECT FROM walk(NULL)) \
                    AND NOT EXISTS (SELECT FROM nearest_to(NULL, 0)) \
                    AND NOT EXISTS (SELECT FROM describe_many(NULL))",
            ),
            Ok(Some(true))
        );
    }

    /// What another session does to the registry has to reach this one, which
    /// already has the model loaded.
    #[pg_test(error = "model not found: shared")]
    fn test_registry_changes_reach_a_loaded_model() {
        register("shared");
        let count = "SELECT count(*) FROM describe('Paris', threshold => 0.01)";
        assert_eq!(Spi::get_one::<i64>(count), Ok(Some(0)));

        let other = write_vindex("replacement");
        // Paris scores nothing on feature 1; give it 0.70 on Berlin's.
        let gates = other.join("gate_vectors.bin");
        let mut bytes = std::fs::read(&gates).expect("read");
        bytes[(6 + 1) * 4..(6 + 2) * 4].copy_from_slice(&0.7f32.to_le_bytes());
        std::fs::write(&gates, bytes).expect("write");
        Spi::run(&format!(
            "UPDATE infer.models SET vindex_path = '{}'",
            other.display()
        ))
        .expect("update");
        assert_eq!(Spi::get_one::<i64>(count), Ok(Some(1)));

        Spi::run("DELETE FROM infer.models").expect("delete");
        Spi::run(count).expect("raises");
    }

    #[pg_test]
    fn test_tokenizer_padding_is_ignored() {
        let dir = write_vindex("padded");
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).expect("read");
        let mut json: serde_json::Value = serde_json::from_str(&text).expect("parse");
        json["padding"] = serde_json::json!({
            "strategy": {"Fixed": 64}, "direction": "Right", "pad_to_multiple_of": null,
            "pad_id": 3, "pad_type_id": 0, "pad_token": "banana",
        });
        std::fs::write(path, json.to_string()).expect("write");
        Spi::run("SELECT infer_create_model('padded', 'padded')").expect("register");
        assert_eq!(
            Spi::get_one::<String>(
                "SELECT target || round(gate_score::numeric, 2) \
                 FROM describe('France', 'padded') LIMIT 1",
            ),
            Ok(Some("Paris0.90".into()))
        );
    }

    #[pg_test(error = "infer() needs a remote or grid model; register one with \
             infer_create_model_remote() or infer_create_model_grid()")]
    fn test_infer_refuses_a_local_model() {
        register("noinfer");
        Spi::run("SELECT * FROM infer('France')").expect("raises");
    }

    /// Register a damaged copy of the tiny model.
    fn register_damaged(name: &str, damage: impl Fn(&Path)) {
        let dir = write_vindex(name);
        damage(&dir);
        Spi::run(&format!("SELECT infer_create_model('{name}', '{name}')")).expect("raises");
    }

    // An allocation this size used to abort the backend, and with it the server.
    #[pg_test(
        error = "INFER vindex error: parse error: index.json: num_layers is 1000000000000, \
                 expected 1..=4096"
    )]
    fn test_absurd_layer_count_is_an_error() {
        register_damaged("huge", |dir| {
            let path = dir.join("index.json");
            let text = std::fs::read_to_string(&path).expect("read");
            let text = text.replace("\"num_layers\":2", "\"num_layers\":1000000000000");
            std::fs::write(path, text).expect("write");
        });
    }

    #[pg_test(
        error = "INFER vindex error: parse error: gate_vectors.bin is 80 bytes but layer 1 ends \
                 at 144; the file is truncated or index.json does not belong to it"
    )]
    fn test_truncated_gates_are_an_error() {
        register_damaged("short", |dir| {
            let path = dir.join("gate_vectors.bin");
            let bytes = std::fs::read(&path).expect("read");
            std::fs::write(path, &bytes[..80]).expect("write");
        });
    }

    #[pg_test]
    fn test_registration_needs_a_grant() {
        // Queries stay open to everyone; anything that makes the server read a
        // path or open a connection does not.
        let owner_only = Spi::get_one::<i64>(
            "SELECT count(*) FROM pg_proc p \
             JOIN pg_depend d ON d.objid = p.oid AND d.deptype = 'e' \
             JOIN pg_extension e ON e.oid = d.refobjid AND e.extname = 'pg_infer' \
             WHERE (p.proname LIKE 'infer_create%' OR p.proname LIKE 'infer_drop%') \
               AND NOT has_function_privilege('public', p.oid, 'EXECUTE')",
        );
        assert_eq!(owner_only, Ok(Some(5)));
    }

    #[pg_test]
    fn test_extension_loads() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
    }

    #[pg_test]
    fn test_gucs_exist() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        Spi::run("SHOW infer.default_model").expect("SHOW default_model failed");
        Spi::run("SHOW infer.data_directory").expect("SHOW data_directory failed");
        Spi::run("SHOW infer.max_memory").expect("SHOW max_memory failed");
        Spi::run("SHOW infer.auto_download").expect("SHOW auto_download failed");
        Spi::run("SHOW infer.gate_threshold").expect("SHOW gate_threshold failed");
        Spi::run("SHOW infer.grid_url").expect("SHOW grid_url failed");
        Spi::run("SHOW infer.grid_poll_interval").expect("SHOW grid_poll_interval failed");
    }

    #[pg_test]
    fn test_guc_default_values() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");

        let max_mem = Spi::get_one::<String>("SHOW infer.max_memory").expect("SHOW failed");
        assert_eq!(max_mem, Some("8192".to_string()));

        let auto_dl = Spi::get_one::<String>("SHOW infer.auto_download").expect("SHOW failed");
        assert_eq!(auto_dl, Some("on".to_string()));

        let data_dir = Spi::get_one::<String>("SHOW infer.data_directory").expect("SHOW failed");
        assert_eq!(data_dir, Some("infer".to_string()));

        let gate_thresh = Spi::get_one::<String>("SHOW infer.gate_threshold").expect("SHOW failed");
        assert_eq!(gate_thresh, Some("0".to_string()));
    }

    #[pg_test]
    fn test_set_default_model() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        Spi::run("SET infer.default_model = 'test_model'").expect("SET failed");
        let val = Spi::get_one::<String>("SHOW infer.default_model").expect("SHOW failed");
        assert_eq!(val, Some("test_model".to_string()));
    }

    #[pg_test]
    fn test_models_table_exists() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        let count = Spi::get_one::<i64>("SELECT count(*) FROM infer.models").expect("query failed");
        assert_eq!(count, Some(0));
    }

    #[pg_test]
    fn test_infer_models_function() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        let count =
            Spi::get_one::<i64>("SELECT count(*) FROM infer_models()").expect("query failed");
        assert_eq!(count, Some(0));
    }

    #[pg_test]
    fn test_drop_nonexistent_model() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        let result =
            Spi::get_one::<String>("SELECT infer_drop_model('nonexistent')").expect("query failed");
        assert!(result.is_some());
    }

    #[pg_test]
    fn test_function_signatures_exist() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");

        for func_name in &[
            "walk",
            "describe",
            "infer",
            "similar_to",
            "similar_to_many",
            "implies",
            "infer_create_model",
            "infer_create_model_remote",
            "infer_create_model_grid",
            "infer_create_models_remote",
            "infer_drop_model",
            "infer_models",
            "infer_distance",
            "nearest_to",
            "infer_show_layers",
            "infer_show_features",
            "infer_show_relations",
            "infer_explain_walk",
            "infer_diff",
            "infer_detect_server",
            "infer_warmup",
            "infer_server_stats",
            "infer_stats",
        ] {
            let exists = Spi::get_one::<bool>(&format!(
                "SELECT EXISTS(SELECT 1 FROM pg_proc WHERE proname = '{}')",
                func_name
            ))
            .expect("query failed");
            assert_eq!(
                exists,
                Some(true),
                "function '{}' not found in pg_proc",
                func_name
            );
        }
    }

    /// The score columns must not be named `confidence`, and the gate-score
    /// functions must agree on one name.
    ///
    /// These columns carry an unnormalised, model-dependent gate magnitude
    /// (BitNet b1.58 reaches 300+ where Gemma-class weights sit at 20--45), so
    /// calling one `confidence` invited callers to read it as a probability
    /// and to port thresholds between models.  `describe()` and
    /// `describe_many()` returned exactly that, while `walk()` said
    /// `activation` and `nearest_to()` said `score` -- four names for one
    /// quantity, against a SQL reference that said `gate_score` throughout.
    ///
    /// NB: `infer_show_features` keeps `score` and `infer_diff` keeps
    /// `score_a`/`score_b`; both match the reference, and diff's suffixes
    /// distinguish the two models being compared.
    #[pg_test]
    fn test_score_columns_are_not_called_confidence() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");

        // pg_get_function_result() renders the OUT parameter names, which is
        // what a caller actually sees as column headings.
        let result_of = |func: &str| -> String {
            Spi::get_one::<String>(&format!(
                "SELECT pg_get_function_result(oid) FROM pg_proc \
                 WHERE proname = '{func}' LIMIT 1"
            ))
            .expect("query failed")
            .unwrap_or_default()
        };

        for func in &[
            "describe",
            "describe_many",
            "describe_layers",
            "walk",
            "nearest_to",
        ] {
            let sig = result_of(func);
            assert!(
                !sig.contains("confidence"),
                "{func} exposes a column named 'confidence'; it is a raw gate \
                 score, so it must be 'gate_score': {sig}"
            );
            assert!(
                sig.contains("gate_score"),
                "{func} should name its score column 'gate_score': {sig}"
            );
        }

        // No function anywhere should call a raw score `confidence`.
        let offenders = Spi::get_one::<i64>(
            "SELECT count(*) FROM pg_proc p \
             JOIN pg_namespace n ON n.oid = p.pronamespace \
             WHERE n.nspname = 'public' \
               AND pg_get_function_result(p.oid) LIKE '%confidence%'",
        )
        .expect("query failed");
        assert_eq!(
            offenders,
            Some(0),
            "some function still returns a column named 'confidence'"
        );
    }

    #[pg_test]
    fn test_distance_operator_exists() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");

        let exists =
            Spi::get_one::<bool>("SELECT EXISTS(SELECT 1 FROM pg_operator WHERE oprname = '<~>')")
                .expect("query failed");
        assert_eq!(exists, Some(true));
    }

    #[pg_test]
    fn test_create_model_nonexistent_path() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        // Creating a model with a path that doesn't exist should fail.
        let result = std::panic::catch_unwind(|| {
            Spi::run("SELECT infer_create_model('bad', '/nonexistent/path/to/vindex')")
                .expect("should not succeed");
        });
        assert!(result.is_err(), "expected error for nonexistent path");
    }

    #[pg_test]
    fn test_new_gucs_exist() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("ext");
        Spi::run("SHOW infer.describe_top_k").expect("describe_top_k");
        Spi::run("SHOW infer.walk_embed_mode").expect("walk_embed_mode");
    }

    #[pg_test]
    fn test_describe_top_k_settable() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("ext");
        Spi::run("SET infer.describe_top_k = 50").expect("SET");
        let val = Spi::get_one::<String>("SHOW infer.describe_top_k").expect("SHOW");
        assert_eq!(val, Some("50".to_string()));
    }

    #[pg_test]
    fn test_similarity_operator_exists() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        let exists =
            Spi::get_one::<bool>("SELECT EXISTS(SELECT 1 FROM pg_operator WHERE oprname = '<~')")
                .expect("query failed");
        assert_eq!(exists, Some(true));
    }

    #[pg_test]
    fn test_implies_operator_exists() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_infer").expect("CREATE EXTENSION failed");
        let exists =
            Spi::get_one::<bool>("SELECT EXISTS(SELECT 1 FROM pg_operator WHERE oprname = '@>')")
                .expect("query failed");
        assert_eq!(exists, Some(true));
    }
}
