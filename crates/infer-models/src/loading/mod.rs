//! Model weight loading — safetensors → ModelWeights.
//!
//! This module handles loading model weights from various formats into
//! the canonical `ModelWeights` struct. All format-specific concerns
//! (MXFP4 dequantization, HF cache resolution) live here.

pub mod safetensors;

pub use safetensors::{
    is_ffn_tensor, load_model_dir, load_model_dir_filtered, load_model_dir_walk_only,
    resolve_model_path,
};
