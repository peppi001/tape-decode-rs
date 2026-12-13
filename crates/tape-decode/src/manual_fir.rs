//! Shared manual FIR basis, matching the GUI's identity-seed correction.
use anyhow::{ensure, Result};
use rustfft::num_complex::Complex64;

#[derive(Clone, Copy, Debug)]
pub struct ManualFir {
    pub delay_us: f64,
    pub even_percent: f64,
    pub odd_percent: f64,
}

impl Default for ManualFir {
    fn default() -> Self {
        Self { delay_us: Self::DEFAULT_DELAY_US, even_percent: -10.0, odd_percent: 10.0 }
    }
}

impl ManualFir {
    /// Target delay chosen to retain the proven 40 MSPS and 17.8977273 MSPS integer offsets.
    pub const DEFAULT_DELAY_US: f64 = 0.260;

    pub fn coefficients(self, rate_mhz: f64) -> Result<(usize, Vec<f64>)> {
        ensure!((2.0..=1000.0).contains(&rate_mhz), "Invalid FIR RF sample rate");
        ensure!((0.025..=2.0).contains(&self.delay_us), "FIR delay must be 0.025 to 2 us");
        ensure!((-25.0..=25.0).contains(&self.even_percent) && (-25.0..=25.0).contains(&self.odd_percent),
            "FIR amplitude and phase must be -25 to +25 percent");
        let d = (self.delay_us * rate_mhz).round().clamp(1.0, 64.0) as usize;
        let (even, odd) = (self.even_percent / 100.0, self.odd_percent / 100.0);
        let mut taps = vec![0.0; 2 * d + 1];
        taps[d] = 1.0;
        taps[0] += even - odd;
        taps[d] -= 2.0 * even;
        taps[2 * d] += even + odd;
        let dc = taps.iter().sum::<f64>();
        taps[d] += 1.0 - dc;
        let correction = taps.iter().enumerate().map(|(i,&v)| (v - if i==d {1.0} else {0.0}).abs()).sum::<f64>();
        ensure!(correction <= 1.0 && taps.iter().map(|v|v.abs()).sum::<f64>() <= 4.0, "FIR correction exceeds the GUI energy limit");
        Ok((d, taps))
    }

    pub(crate) fn response(self, rate_mhz: f64, n: usize) -> Result<Option<Vec<Complex64>>> {
        let (anchor, taps) = self.coefficients(rate_mhz)?;
        if self.even_percent == 0.0 && self.odd_percent == 0.0 { return Ok(None); }
        ensure!(n >= 2 && n % 2 == 0 && anchor <= crate::decode::BLOCKCUT.min(n/2-1)/4
            && anchor <= crate::decode::BLOCKCUT_END.min(n/2-1)/4, "FIR support exceeds FFT block margins");
        let mut response = Vec::with_capacity(n/2+1);
        for k in 0..=n/2 {
            let omega = std::f64::consts::TAU * k as f64 / n as f64;
            let mut h = Complex64::new(0.0,0.0);
            for (i,&tap) in taps.iter().enumerate() {
                if tap == 0.0 { continue; }
                let (sin,cos) = (-omega*(i as f64-anchor as f64)).sin_cos();
                h += Complex64::new(tap*cos,tap*sin);
            }
            if k==0 || k==n/2 { h.im=0.0; }
            response.push(h);
        }
        Ok(Some(response))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preferred_values_match_tested_rates() {
        for (rate, delay) in [(40.0,10),(17.8977273,5),(28.6363636,7),(14.3181818,4)] {
            let (d,t) = ManualFir::default().coefficients(rate).unwrap();
            assert_eq!(d,delay);
            assert_eq!(t.len(),2*d+1);
            assert!((t[0]+0.2).abs()<1e-12 && (t[d]-1.2).abs()<1e-12);
            assert!(t.iter().enumerate().all(|(i,&v)|i==0||i==d||v==0.0));
            assert!((t.iter().sum::<f64>()-1.0).abs()<1e-12);
        }
    }
    #[test]
    fn default_response_matches_proven_manual_delays() {
        let n=crate::decode::BLOCKSIZE;
        for (rate, manual_delay) in [(40.0,0.250),(17.8977273,0.280)] {
            let automatic=ManualFir::default();
            let manual=ManualFir{delay_us:manual_delay,..automatic};
            assert_eq!(automatic.coefficients(rate).unwrap(),manual.coefficients(rate).unwrap());
            assert_eq!(automatic.response(rate,n).unwrap(),manual.response(rate,n).unwrap());
        }
        let explicit=ManualFir{delay_us:0.250,..Default::default()};
        assert_eq!(explicit.coefficients(17.8977273).unwrap().0,4);
        assert_ne!(explicit.response(17.8977273,n).unwrap(),ManualFir::default().response(17.8977273,n).unwrap());
    }
    #[test]
    fn rejects_invalid_and_skips_identity() {
        assert!(ManualFir{delay_us:f64::NAN,..Default::default()}.coefficients(40.0).is_err());
        assert!(ManualFir{odd_percent:30.0,..Default::default()}.coefficients(40.0).is_err());
        assert!(ManualFir{even_percent:0.0,odd_percent:0.0,..Default::default()}.response(40.0,crate::decode::BLOCKSIZE).unwrap().is_none());
    }
}
