//! Burst-locked quadrature decoder for the editor only.
//! The input is already upconverted, separate 4-fsc chroma, not RF or composite video.
//! No luma/chroma separation, temporal color filtering or output modification occurs here.
use crate::{Geometry,System};
use num_complex::Complex64 as C;

#[derive(Clone,Copy,Debug)]
pub(crate) struct Levels {
    pub black:f64,pub white:f64,pub burst_start:Option<usize>,pub burst_end:Option<usize>,
}
#[derive(Debug)]
pub struct ColorPreview {pub original_rgb:Vec<u8>,pub corrected_rgb:Vec<u8>}
fn byte(v:f64)->u8{(255.0*v).round().clamp(0.0,255.0) as u8}
#[inline]
fn quadrature(x:usize)->C{
    match x%4{0=>C::new(1.0,0.0),1=>C::new(0.0,-1.0),2=>C::new(-1.0,0.0),_=>C::new(0.0,1.0)}
}
fn burst(row:&[u16],start:usize,end:usize)->C{
    let n=end-start;
    let mean=row[start..end].iter().map(|&v|v as f64).sum::<f64>()/n as f64;
    let mut z=C::default();
    for x in start..end{z+=quadrature(x)*(row[x] as f64-mean);}
    z*(2.0/n as f64)
}
fn rgb(y:u16,u:f64,v:f64,levels:Levels)->[u8;3]{
    // Standard analog color-difference axes, U=.493(B-Y), V=.877(R-Y).
    let y=(y as f64-levels.black)/(levels.white-levels.black);
    let r=y+v/0.877;
    let b=y+u/0.493;
    let g=(y-0.299*r-0.114*b)/0.587;
    [byte(r),byte(g),byte(b)]
}
pub(crate) fn decode(g:&Geometry,levels:Levels,chroma:&[u16],original:&[u16],corrected:&[u16])->Option<ColorPreview>{
    let (top,bottom)=g.bounds();
    let w=g.x1-g.x0;
    let n=w*(bottom-top);
    if chroma.len()!=g.samples()||original.len()!=n||corrected.len()!=n{return None}
    let start=levels.burst_start?;
    let end=levels.burst_end?;
    // Use whole carrier periods to reject the other quadrature and DC.
    let end=start+(end.checked_sub(start)?/4)*4;
    if end>g.x0||start>=end||end-start<16{return None}
    let bursts:Vec<C>=chroma.chunks_exact(g.width).map(|row|burst(row,start,end)).collect();
    let mut amplitudes:Vec<f64>=bursts[top..bottom].iter().map(|z|z.norm()).filter(|&a|a>200.0).collect();
    if amplitudes.len()<4{return None}
    amplitudes.sort_by(f64::total_cmp);
    let median=amplitudes[amplitudes.len()/2];
    let threshold=(median*0.20).max(200.0);
    // PAL local row-carrier phase advances by about -90 degrees per line.
    // The swinging burst contributes +90 or -90 degrees, so consecutive
    // valid row bursts are approximately parallel or antiparallel. Their
    // alternating correlation resolves the V-axis switch without assuming
    // a particular field index or a fixed burst phase at the first pixel.
    let mut pal_even_sign=1.0;
    if g.system==System::PAL{
        let mut score=0.0;let mut pairs=0usize;
        for r in top..bottom-1{
            let a=bursts[r];let b=bursts[r+1];
            let na=a.norm();let nb=b.norm();
            if na<threshold||nb<threshold{continue}
            score+=(a*b.conj()).re/(na*nb)*if r%2==0{1.0}else{-1.0};
            pairs+=1;
        }
        // Do not guess colors if the alternating sequence is ambiguous.
        if pairs<4||score.abs()<pairs as f64*0.20{return None}
        pal_even_sign=score.signum();
    }
    // Tape decoders may normalize burst to different digital amplitudes.
    // Map the robust field median to nominal burst peak relative to luma.
    // This is a preview-level calibration, not a reference color decoder.
    let gain=match g.system{System::PAL=>3.0/14.0,System::NTSC=>0.20}/median;
    let mut a=Vec::with_capacity(n*3);
    let mut b=Vec::with_capacity(n*3);
    // A small symmetric Gaussian low-pass after synchronous demodulation.
    // At 4-fsc it rejects the 2-fsc mixer image and retains VHS chroma bandwidth.
    let radius=12isize;
    let mut weights:Vec<f64>=(-radius..=radius).map(|j|(-0.5*(j as f64/3.5).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum();for v in &mut weights{*v/=sum;}
    let mut mixed=vec![C::default();g.width];
    for r in top..bottom{
        let z=bursts[r];
        let amp=z.norm();
        let row=&chroma[r*g.width..(r+1)*g.width];
        let s=if r%2==0{pal_even_sign}else{-pal_even_sign};
        let valid=amp>=threshold;
        let reference=if valid {
            // Phasor convention: C=Re[(s*V-i*U)*exp(i*theta)].
            // PAL burst is proportional to (s+i), NTSC burst to i.
            let expected=match g.system{
                System::PAL=>C::new(s,1.0)*std::f64::consts::FRAC_1_SQRT_2,
                System::NTSC=>C::new(0.0,1.0),
            };
            (z/amp*expected.conj()).conj()
        }else{C::default()};
        if valid{
            for (x,v) in mixed.iter_mut().enumerate(){*v=quadrature(x)*(row[x] as f64-32767.0);}
        }
        for x in g.x0..g.x1{
            let i=(r-top)*w+x-g.x0;
            let (u,v)=if valid {
                let mut q=C::default();
                for (j,&k) in (-radius..=radius).zip(&weights){
                    let ix=(x as isize+j).clamp(g.x0 as isize,(g.x1-1) as isize) as usize;
                    q+=mixed[ix]*k;
                }
                q*=reference*(2.0*gain);
                (-q.im,q.re*if g.system==System::PAL{s}else{1.0})
            }else{(0.0,0.0)};
            a.extend(rgb(original[i],u,v,levels));
            b.extend(rgb(corrected[i],u,v,levels));
        }
    }
    Some(ColorPreview{original_rgb:a,corrected_rgb:b})
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn known_color_axes_and_alternating_pal_switch(){
        for system in [System::PAL,System::NTSC]{
            let g=Geometry{system,width:256,height:64,sample_rate:if system==System::PAL{17734375.0}else{14318181.818},x0:80,x1:240};
            // PAL bounds are fixed for real supported geometry.
            let g=if system==System::PAL{Geometry{width:1135,height:313,x0:185,x1:1107,..g}}else{g};
            let levels=Levels{black:10000.0,white:50000.0,burst_start:Some(24),burst_end:Some(56)};
            let (top,bottom)=g.bounds();
            let n=(bottom-top)*(g.x1-g.x0);
            let y=vec![30000;n];
            let corrected=vec![32000;n];
            let burst_amp=8000.0;
            for even_sign in [-1.0,1.0]{
                // Encode red-biased, blue-deficient color in the standard axes.
                let mut c=vec![32767u16;g.samples()];
                for r in 0..g.height{
                    let s=if system==System::PAL{if r%2==0{even_sign}else{-even_sign}}else{1.0};
                    let theta=if system==System::PAL{0.37-r as f64*std::f64::consts::FRAC_PI_2}else{0.37+r as f64*std::f64::consts::PI};
                    let rot=C::from_polar(1.0,theta);
                    let burst=if system==System::PAL{C::new(s,1.0)*std::f64::consts::FRAC_1_SQRT_2}else{C::new(0.0,1.0)};
                    let gain=if system==System::PAL{3.0/14.0}else{0.20};
                    let signal=C::new(s*0.16,0.10)*(burst_amp/gain);
                    for x in 24..g.x1{
                        let z=if x<56{burst*burst_amp}else if x>=g.x0{signal}else{C::default()};
                        c[r*g.width+x]=(32767.0+(z*rot*quadrature(x).conj()).re).round() as u16;
                    }
                }
                let p=decode(&g,levels,&c,&y,&corrected).unwrap();
                let i=3*((bottom-top)/2*(g.x1-g.x0)+32);
                let expected=rgb(30000,-0.10,0.16,levels);
                for k in 0..3{
                    assert!((p.original_rgb[i+k] as i32-expected[k] as i32).abs()<=2);
                    assert!((p.corrected_rgb[i+k] as i32-p.original_rgb[i+k] as i32-13).abs()<=2);
                }
            }
            assert!(decode(&g,levels,&vec![32767;g.samples()],&y,&corrected).is_none());
        }
    }
}
