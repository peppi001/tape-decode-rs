//! PAL Extreme path with f32 spectra and field history.
use super::{valid_row,FieldMeta,Geometry};
use super::dsp32::*;

use num_complex::Complex32 as C;
type Real=f32;
include!("pal_core.rs");
