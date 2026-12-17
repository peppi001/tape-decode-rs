//! Opt-in PAL Extreme Detail path with f32 spectra and field history.
use super::{valid_row,FieldMeta,Geometry};
use super::dsp32::*;
use super::detail::protect_spatial_edges32 as protect_spatial_edges;
use num_complex::Complex32 as C;
type Real=f32;
include!("pal_core.rs");
