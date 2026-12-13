//! Single-field separable crosshatch rejection, ported from 62ec9a3.
//! No FFTs, nested workers, trigonometry per pixel, or temporal buffering.
use crate::DropOuts;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CrosshatchBand {
    pub center_hz: f64,
    /// Approximate half-width at half amplitude of the horizontal response.
    pub half_width_hz: f64,
    pub line_phase: f64,
    pub line_radius: usize,
    pub strength: f32,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CrosshatchParams {
    /// None selects standard-specific fast defaults; [] disables all.
    pub bands: Option<Vec<CrosshatchBand>>,
    pub chroma_threshold: f32,
    pub chroma_ramp: f32,
    pub max_correction: f32,
}
impl Default for CrosshatchParams {
    fn default() -> Self {
        Self { bands: None, chroma_threshold: 300.0, chroma_ramp: 1500.0, max_correction: 2500.0 }
    }
}


use anyhow::{bail, Result};

struct Band {
    carrier: Vec<[f32; 2]>,
    vertical: Vec<(isize, f32)>,
    radius: usize,
    horizontal_radius: usize,
    strength: f32,
}

pub(crate) struct CrosshatchPlan {
    width: usize,
    pal: bool,
    bands: Vec<Band>,
    threshold: f32,
    inv_ramp: f32,
    max_correction: f32,
}

pub(super) fn default_bands(pal: bool, line_us: f64) -> Vec<CrosshatchBand> {
    let band = |center_hz, half_width_hz, line_phase, strength| CrosshatchBand {
        center_hz, half_width_hz, line_phase, line_radius: 8, strength,
    };
    if pal {
        vec![band(1_254_000.0, 140_000.0, 0.25, 0.99)]
    } else {
        let fundamental = 40.0e6 / line_us;
        vec![band(fundamental, 140_000.0, 0.25, 0.85),
             band(2.0 * fundamental, 150_000.0, 0.5, 0.90)]
    }
}

impl CrosshatchPlan {
    pub(crate) fn new(width: usize, rate: f64, line_us: f64, pal: bool, p: CrosshatchParams) -> Result<Option<Self>> {
        if width < 32 || !rate.is_finite() || rate <= 0.0 ||
            !line_us.is_finite() || line_us <= 0.0 ||
            !(0.0..=32768.0).contains(&p.chroma_threshold) ||
            !(1.0..=32768.0).contains(&p.chroma_ramp) ||
            !(0.0..=8192.0).contains(&p.max_correction)
        { bail!("Invalid crosshatch settings"); }
        let configs = p.bands.unwrap_or_else(|| default_bands(pal, line_us));
        if configs.len() > 5 { bail!("Crosshatch supports at most five bands"); }
        let mut bands = Vec::new();
        for b in configs {
            if !(0.0..=1.0).contains(&b.strength) ||
                !(30_000.0..=500_000.0).contains(&b.half_width_hz) ||
                !b.center_hz.is_finite() || b.center_hz <= b.half_width_hz ||
                b.center_hz + b.half_width_hz >= rate/2.0 ||
                !(b.line_phase == 0.25 || b.line_phase == 0.5) ||
                !(2..=12).contains(&b.line_radius) || b.line_radius%2 != 0
            { bail!("Invalid crosshatch band: check frequency, width, phase, radius and strength"); }
            if b.strength == 0.0 { continue; }
            let radius = b.line_radius;
            // Gaussian-windowed real vertical projector. For quarter-line
            // phase, odd taps have zero weight; the half-line mode alternates.
            // Normalize positive and negative sums separately for unity
            // target response and zero DC response.
            let mut vertical = Vec::new();
            for d in -(radius as isize)..=radius as isize {
                let sign = if b.line_phase == 0.25 {
                    if d%2 != 0 { continue; }
                    if (d/2)%2 == 0 {1.0} else {-1.0}
                } else if d%2 == 0 {1.0} else {-1.0};
                let weight = sign * (-0.5*(d as f64/(radius as f64/2.0)).powi(2)).exp();
                vertical.push((d, weight as f32));
            }
            let pos: f32 = vertical.iter().map(|&(_,v)|v.max(0.0)).sum();
            let neg: f32 = vertical.iter().map(|&(_,v)|(-v).max(0.0)).sum();
            for (_,v) in &mut vertical {
                *v *= 0.5 / if *v > 0.0 {pos} else {neg};
            }
            // Two centered boxcar passes on a complex baseband signal give
            // a narrow triangular-window response at constant work/sample.
            let length = ((0.443*rate/b.half_width_hz).round() as usize).max(3) | 1;
            let horizontal_radius = length/2;
            if horizontal_radius*2 >= width/2 { bail!("Crosshatch horizontal window is too long"); }
            let carrier = (0..width).map(|x|{
                let (s,c) = (std::f64::consts::TAU*b.center_hz*x as f64/rate).sin_cos();
                [c as f32,s as f32]
            }).collect();
            bands.push(Band { carrier, vertical, radius, horizontal_radius, strength:b.strength });
        }
        if bands.is_empty() || p.max_correction == 0.0 { return Ok(None); }
        Ok(Some(Self { width, pal, bands, threshold:p.chroma_threshold,
            inv_ramp:1.0/p.chroma_ramp, max_correction:p.max_correction }))
    }

    pub(crate) fn apply(&self, y: &mut [u16], chroma: &[u16], x0: usize, x1: usize, dropouts: Option<&DropOuts>) {
        let w = self.width;
        if y.len()!=chroma.len() || y.len()%w!=0 || x0<1 || x1>w-2 || x1<=x0+24 { return; }
        let h=y.len()/w;
        let bottom=h.saturating_sub(if self.pal {3} else {4});
        let top=24;
        if bottom<=top+24 { return; }
        let src=y.to_vec();
        let mut valid=vec![true;h];
        if let Some(d)=dropouts {
            for &r in &d.field_line {
                let lo=r.saturating_sub(2).min(h);
                let hi=r.saturating_add(2).min(h);
                valid[lo..hi].fill(false);
            }
        }
        let mut vert=vec![0.0_f32;w];
        let mut mix=vec![[0.0_f32;2];w];
        let mut tmp=mix.clone();
        let mut filtered=mix.clone();
        let mut correction=vec![0.0_f32;w];
        for r in top..bottom {
            if !valid[r] { continue; }
            let row=&src[r*w..(r+1)*w];
            correction.fill(0.0);
            let mut any=false;
            for b in &self.bands {
                if r<top+b.radius || r+b.radius>=bottom ||
                    !valid[r-b.radius..=r+b.radius].iter().all(|&v|v) { continue; }
                any=true;
                vert.fill(0.0);
                // DC cancels in differences to the center line. Contiguous
                // row loops are vectorizable; the center coefficient drops out.
                for &(d,weight) in &b.vertical {
                    if d==0 {continue;}
                    let rr=(r as isize+d) as usize;
                    let other=&src[rr*w..(rr+1)*w];
                    for ((v,&a),&c) in vert[x0..x1].iter_mut().zip(&other[x0..x1]).zip(&row[x0..x1]) {
                        *v += weight*(a as f32-c as f32);
                    }
                }
                for ((m,&v),&cs) in mix[x0..x1].iter_mut().zip(&vert[x0..x1]).zip(&b.carrier[x0..x1]) {
                    *m=[v*cs[0],v*cs[1]];
                }
                mean_complex(&mix[x0..x1], &mut tmp[x0..x1], b.horizontal_radius);
                mean_complex(&tmp[x0..x1], &mut filtered[x0..x1], b.horizontal_radius);
                let fade=(r-(top+b.radius)).min(bottom-1-b.radius-r) as f32;
                let gain=2.0*b.strength*(fade/6.0).min(1.0);
                for ((v,&q),&cs) in correction[x0..x1].iter_mut().zip(&filtered[x0..x1]).zip(&b.carrier[x0..x1]) {
                    *v += gain*(q[0]*cs[0]+q[1]*cs[1]);
                }
            }
            if !any {continue;}
            let c=&chroma[r*w..(r+1)*w];
            let dst=&mut y[r*w..(r+1)*w];
            for x in x0..x1 {
                // Approximate quadrature envelope from four already
                // decoded chroma samples. Insensitive to phase and DC.
                let a=c[x-1] as f32-c[x+1] as f32;
                let b=c[x] as f32-c[x+2] as f32;
                let amp=0.5*(a*a+b*b).sqrt();
                let t=((amp-self.threshold)*self.inv_ramp).clamp(0.0,1.0);
                let gate=t*t*(3.0-2.0*t);
                let fade=((x-x0).min(x1-1-x) as f32/12.0).min(1.0);
                let delta=(correction[x]*gate).clamp(-self.max_correction,self.max_correction)*fade;
                dst[x]=(row[x] as f32-delta).round_ties_even().clamp(0.0,65535.0) as u16;
            }
        }
    }
}

/// Centered sliding complex mean, replicating boundary values. The
/// number of operations is independent of the selected bandwidth.
fn mean_complex(input:&[[f32;2]], output:&mut [[f32;2]], radius:usize) {
    let n=input.len();
    let mut sum=[0.0_f32;2];
    let inv=1.0/(2*radius+1) as f32;
    for d in 0..=2*radius {
        let v=input[d.saturating_sub(radius).min(n-1)];
        sum[0]+=v[0];sum[1]+=v[1];
    }
    for i in 0..n {
        output[i]=[sum[0]*inv,sum[1]*inv];
        let remove=input[i.saturating_sub(radius)];
        let add=input[(i+radius+1).min(n-1)];
        sum[0]+=add[0]-remove[0];sum[1]+=add[1]-remove[1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const W:usize=1135;
    const H:usize=313;
    const RATE:f64=17_734_375.0;
    fn plan()->CrosshatchPlan {
        CrosshatchPlan::new(W,RATE,64.0,true,Default::default()).unwrap().unwrap()
    }
    #[test]
    fn exact_bypass_and_bounds() {
        let p=plan();
        let mut y=vec![30000u16;W*H];
        let chroma:Vec<u16>=(0..W*H).map(|i|if i%4<2{36000}else{29000}).collect();
        p.apply(&mut y,&chroma,185,1107,None);
        assert!(y.iter().all(|&v|v==30000));
        let p=CrosshatchParams{bands:Some(vec![]),..Default::default()};
        assert!(CrosshatchPlan::new(W,RATE,64.0,true,p).unwrap().is_none());
    }
    #[test]
    fn suppresses_pal_mode_preserves_chroma_free_and_dc() {
        let p=plan();
        let y:Vec<u16>=(0..W*H).map(|i|{
            let phase=std::f64::consts::TAU*(1_254_000.0*(i%W) as f64/RATE+0.25*(i/W) as f64);
            (30000.0+1000.0*phase.cos()).round() as u16
        }).collect();
        let c:Vec<u16>=(0..W*H).map(|i|if i%4<2{39000}else{26000}).collect();
        let mut out=y.clone();
        p.apply(&mut out,&c,185,1107,None);
        let rms=|a:&[u16]| (80..230).flat_map(|r| (300..950).map(move |x| (a[r*W+x] as f64-30000.0).powi(2))).sum::<f64>();
        assert!(rms(&out)<0.02*rms(&y));
        for r in 0..H {
            assert_eq!(&out[r*W..r*W+185],&y[r*W..r*W+185]);
            assert_eq!(&out[r*W+1107..(r+1)*W],&y[r*W+1107..(r+1)*W]);
        }
        let mut out=y.clone();
        p.apply(&mut out,&vec![32768;W*H],185,1107,None);
        assert_eq!(out,y);
        let mut out=y.clone();
        let dod=DropOuts{field_line:vec![120],startx:vec![0],endx:vec![W]};
        p.apply(&mut out,&c,185,1107,Some(&dod));
        assert_eq!(&out[110*W..130*W],&y[110*W..130*W]);
    }
    #[test]
    fn rejects_invalid_band() {
        let p=CrosshatchParams{bands:Some(vec![CrosshatchBand{
            center_hz:1_254_000.0,half_width_hz:140_000.0,line_phase:0.25,line_radius:1,strength:1.0
        }]),..Default::default()};
        assert!(CrosshatchPlan::new(W,RATE,64.0,true,p).is_err());
    }
}
