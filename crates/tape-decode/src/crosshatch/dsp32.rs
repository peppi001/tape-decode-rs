//! Single precision buffers, FFT plans and convolution for PAL Extreme Detail.
use super::dsp::{index,pal_notch_mask};
use super::detail::convolve;
use num_complex::Complex32 as C;
use rayon::prelude::*;
use rustfft::{Fft,FftPlanner};
use std::{collections::HashMap,sync::Arc,cell::RefCell};
use std::ops::{Add,Mul};
use std::cell::Cell;
type Real=f32;
thread_local! {
    static PAL_FFT_PLANNER: RefCell<FftPlanner<f32>> = RefCell::new(FftPlanner::new());
    static GAUSSIAN_PLANS: RefCell<HashMap<(usize,u64),Arc<GaussianFftPlan>>> = RefCell::new(HashMap::new());
    static FFT_GAUSSIAN: Cell<bool> = const { Cell::new(true) };
}
pub(super) use super::dsp::{parallel_min_len,field_worker,Shape,Boundary};
include!("dsp_core.rs");
