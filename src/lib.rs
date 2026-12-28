//! CLCDH: causal light-cone intelligence grid with analog advective event horizons.
//!
//! `Sim::step` advances pure local causal dynamics; `Sim::refresh_diagnostics`
//! computes read-only horizon and clock-phase metrics without altering dynamics.

pub mod config;
pub mod io;
pub mod png;
pub mod sim;
