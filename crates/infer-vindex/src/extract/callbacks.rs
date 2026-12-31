//! Build callbacks and utilities for vindex construction.
//!
//! Shared by the build pipeline and the weight writer.

/// Callbacks for index build progress.
pub trait IndexBuildCallbacks {
    fn on_stage(&mut self, _stage: &str) {}
    fn on_layer_start(&mut self, _component: &str, _layer: usize, _total: usize) {}
    fn on_feature_progress(
        &mut self,
        _component: &str,
        _layer: usize,
        _done: usize,
        _total: usize,
    ) {
    }
    fn on_layer_done(&mut self, _component: &str, _layer: usize, _elapsed_ms: f64) {}
    fn on_stage_done(&mut self, _stage: &str, _elapsed_ms: f64) {}
}

pub struct SilentBuildCallbacks;
impl IndexBuildCallbacks for SilentBuildCallbacks {}
