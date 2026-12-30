/// Unified error type for pg_infer operations.
#[derive(Debug, thiserror::Error)]
pub enum PgInferError {
    #[error("INFER vindex error: {0}")]
    Vindex(#[from] infer_vindex::VindexError),

    #[error("INFER model error: {0}")]
    Model(#[from] infer_models::ModelError),

    #[error("model not found: {name}")]
    ModelNotFound { name: String },

    #[error("no default model configured — SET infer.default_model first")]
    NoDefaultModel,

    #[error("tokenization failed: {0}")]
    Tokenize(String),

    #[error("empty prompt")]
    EmptyPrompt,

    #[error("path not permitted: {path} is not under allowed directory {allowed}")]
    PathNotPermitted { path: String, allowed: String },

    #[error("operation '{operation}' is not supported by the remote backend")]
    RemoteUnsupported { operation: String },

    #[error(
        "infer() needs a remote or grid model; register one with \
         infer_create_model_remote() or infer_create_model_grid()"
    )]
    InferNeedsServer,

    #[error("remote inference error: {0}")]
    #[allow(dead_code)] // Constructed by RemoteBackend in Phase C2.
    Remote(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("{0}")]
    Internal(String),

    #[error("SPI error: {0}")]
    Spi(#[from] pgrx::spi::SpiError),
}
