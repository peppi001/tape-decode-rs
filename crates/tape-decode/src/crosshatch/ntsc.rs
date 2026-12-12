// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! NTSC single-pass phase-selective crosshatch correction.
use super::{valid_row,FieldMeta,Geometry};
use crate::crosshatch::dsp::*;
use rayon::prelude::*;
use num_complex::Complex64 as C;
const R:Boundary=Boundary::Reflect;
use std::time::Instant;
// The NTSC inputs are bounded 16-bit samples and all intermediate
// amplitudes remain far inside the safe f64 squaring range.
#[inline]
fn amplitude(v:C)->f64{v.norm_sqr().sqrt()}
fn amplitudes(a:&[C])->Vec<f64>{map(a,|v|v.norm_sqr().sqrt())}
fn edges(a:&[f64],s:Shape)->Vec<f64>{
    let lo=blur(a,s,0.8,7.0,R);
    let mut delta=vec![0.0;s.len()];
    delta.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,dst)|{
        let row=&lo[r*s.w..(r+1)*s.w];
        let prev=(r+s.h-1)%s.h;
        let above=&lo[prev*s.w..(prev+1)*s.w];
        let mut left=row[s.w-1];
        for ((d,&v),&u) in dst.iter_mut().zip(row).zip(above){
            *d=(v-left).abs()+(v-u).abs();
            left=v;
        }
    });
    max_filter(&blur(&delta,s,1.0,2.0,R),s,1,4)
}
// One analysis of the input luma, one envelope per harmonic,
// one projection per phase mode, and a single final subtraction.
// The strong and weak gates are blended as complementary attenuation,
// not as two full-strength estimates of the same interference.
pub(super) fn correct(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry)->(Vec<u16>,[f64;3]){
    correct_with_strength(y,c,m,g,1.0,1.0)
}
pub(super) fn correct_with_strength(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,fundamental:f64,second:f64)->(Vec<u16>,[f64;3]){
    let s=g.shape();
    let began=Instant::now();
    let ch={
        let a=map(c,|&v|v as f64-32767.0);
        blur(&amplitudes(&env_fused(&a,&carrier(s.w,0.25),s,6.0,R)),s,1.2,5.0,R)
    };
    let chroma_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let a=real(y);
    let cg2=map(&ch,|v|smooth((v-2500.0)/6500.0));
    let cg3=map(&ch,|v|smooth((v-1800.0)/4500.0));
    let edge=edges(&a,s);
    let eg2=map(&edge,|v|(1.0/(1.0+(v/420.0).powi(2))).sqrt());
    let eg3=map(&edge,|v|(1.0/(1.0+(v/650.0).powi(2))).sqrt());
    let hp={
        let mut low=gaussian(&a,s,14.0,false,R);
        low.par_iter_mut().with_min_len(parallel_min_len()).zip(a.par_iter()).for_each(|(v,&src)|*v=src-*v);
        low
    };
    let mut corr=vec![0.0;s.len()];
    let (top,bottom)=g.bounds();
    let modes1=[(0.25,0.85,65.0),(-0.25,0.85,65.0)];
    let modes2=[(0.5,0.99,80.0)];
    // Use narrow horizontal envelopes to follow local interference.
    // They follow local changes in the interference more closely.
    for (h,sigma,modes) in [
        (1,12.0,&modes1[..]),
        (2,11.0,&modes2[..])
    ]{
        let carr=carrier(s.w,40.0*h as f64/s.w as f64);
        let q=env_fused(&hp,&carr,s,sigma,R);
        let mag=gaussian(&amplitudes(&q),s,2.2,true,R);
        // Keep coherent texture out of the weak-mode confidence denominator.
        // Work in the shared envelope, never on a second corrected Y field.
        let baseline=gaussian(&q,s,2.2,true,R);
        let alternating={
            let mut buf=baseline;
            buf.par_iter_mut().with_min_len(parallel_min_len()).zip(q.par_iter()).for_each(|(v,&src)|*v=src-*v);
            buf
        };
        let weak_mag=gaussian(&amplitudes(&alternating),s,2.2,true,R);
        let es:Vec<Vec<C>>=modes.iter().map(|&(mode,_,_)|project_fused(&alternating,s,mode)).collect();
        let energies:Vec<f64>=if modes.len()==2 {
            es.iter().map(|e|{
                let sum:f64=(top..bottom).map(|r|(g.x0..g.x1).map(|x|{
                    let i=r*s.w+x;
                    (amplitude(e[i])*cg3[i]).powi(2)
                }).sum::<f64>()).sum();
                sum/((bottom-top)*(g.x1-g.x0)) as f64
            }).collect()
        }else{Vec::new()};
        for (k,e) in es.iter().enumerate(){
            let (_,gain,threshold)=modes[k];
            let ratio=if energies.len()==2{smooth((energies[k]/(energies[1-k]+1e-6)-0.8)/0.8)}else{1.0};
            corr.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
                if r<top||r>=bottom||!valid_row(m,r){return}
                let start=r*s.w;
                for x in g.x0..g.x1{
                    let i=start+x;
                    let amp=amplitude(e[i]);
                    let purity=amp/(mag[i]+1e-6);
                    let strong=gain*cg2[i]*eg2[i]*smooth((purity-0.50)/0.35)*smooth((amp-threshold)/threshold);
                    let weak_purity=amp/(weak_mag[i]+1e-6);
                    let weak=0.98*cg3[i]*eg3[i]*smooth((weak_purity-0.35)/0.40)*smooth((amp-22.0)/65.0)*ratio*1.0;
                    // Cap each projected mode at a unit attenuation. The
                    // residual contribution acts only on the unremoved part
                    // of that mode, rather than subtracting it twice.
                    let weight=(strong+(1.0-strong)*weak).clamp(0.0,1.0);
                    row[x]+=weight*(e[i]*carr[x].conj()).re*(if h==1 {fundamental} else {second});
                }
            });
        }
    }
    let analysis_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    // Chroma and edge gates have already been applied per mode. Preserve
    // the original active-area taper, dropout mask and ties-even rounding.
    let mut out=y.to_vec();
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(r,row)|{
        if r<top||r>=bottom||!valid_row(m,r){return}
        let taper=((r-top).min(bottom-1-r) as f64/5.0).min(1.0);
        for x in g.x0..g.x1{
            let horizontal=((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0);
            if horizontal!=0.0{row[x]=u16_round(row[x] as f64-1.0*horizontal*taper*corr[r*s.w+x]);}
        }
    });
    (out,[chroma_seconds,analysis_seconds,began.elapsed().as_secs_f64()])
}


#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn protected_samples_and_field_worker_are_exact(){
        let g=Geometry{system:crate::crosshatch::System::NTSC,width:910,height:263,sample_rate:14318181.81818182,x0:134,x1:894};
        let y:Vec<_>=(0..g.samples()).map(|i|(28000+(i*71%3500)) as u16).collect();
        let c:Vec<_>=(0..g.samples()).map(|i|[43767,32767,21767,32767][i%4]).collect();
        let mut m=FieldMeta::default();m.dropouts.field_line.push(120);
        let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let a=pool.install(||with_fft_gaussian(true,||correct(&y,&c,&m,&g).0));
        let b=pool.install(||field_worker(||with_fft_gaussian(true,||correct(&y,&c,&m,&g).0)));
        assert_eq!(a,b);
        let (top,bottom)=g.bounds();
        for i in 0..g.samples(){
            let r=i/g.width;let x=i%g.width;
            if r<top||r>=bottom||x<=g.x0||x>=g.x1||!valid_row(&m,r){assert_eq!(a[i],y[i]);}
        }
    }
}
