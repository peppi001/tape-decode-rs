// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! Shared numerical primitives. Boundary conventions follow SciPy ndimage.
use num_complex::Complex64 as C;
use rayon::prelude::*;
use rustfft::{Fft,FftPlanner};
use std::{collections::HashMap,sync::Arc,cell::RefCell};
use std::ops::{Add, Mul};
use std::cell::Cell;

thread_local! {
    static FIELD_WORKER: Cell<bool> = const { Cell::new(false) };
    // These plans are used only by the fixed PAL geometries.
    static PAL_FFT_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
    static PAL_NOTCH_MASKS: RefCell<HashMap<(usize,usize,u64,Option<[u64;6]>),Arc<Vec<f64>>>> = RefCell::new(HashMap::new());
    static FFT_GAUSSIAN: Cell<bool> = const { Cell::new(false) };
    static GAUSSIAN_PLANS: RefCell<HashMap<(usize,u64),Arc<GaussianFftPlan>>> = RefCell::new(HashMap::new());
}
// Disable splitting of indexed Rayon primitives when a field itself is a
// work item. No extra thread pool is created; one Rayon worker owns a field.
pub(crate) fn parallel_min_len() -> usize {
    FIELD_WORKER.with(|v| if v.get() { usize::MAX } else { 1 })
}
pub(crate) fn field_worker<T>(f: impl FnOnce() -> T) -> T {
    FIELD_WORKER.with(|flag| {
        struct Reset<'a>(&'a Cell<bool>, bool);
        impl Drop for Reset<'_> { fn drop(&mut self) { self.0.set(self.1); } }
        let _reset = Reset(flag, flag.replace(true));
        f()
    })
}

// The choice is scoped to the field, not a process-wide setting.
pub(crate) fn with_fft_gaussian<T>(enabled:bool,f:impl FnOnce()->T)->T{
    FFT_GAUSSIAN.with(|flag|{
        struct Reset<'a>(&'a Cell<bool>,bool);
        impl Drop for Reset<'_>{fn drop(&mut self){self.0.set(self.1);}}
        let _reset=Reset(flag,flag.replace(enabled));
        f()
    })
}

#[derive(Clone, Copy)]
pub struct Shape { pub h: usize, pub w: usize }
impl Shape {
    pub fn len(self) -> usize { self.h * self.w }
    pub fn transpose(self) -> Self { Self { h: self.w, w: self.h } }
}
#[derive(Clone, Copy)]
pub enum Boundary { Reflect, Nearest, Mirror }
pub fn index(i: isize, n: usize, b: Boundary) -> usize {
    if n <= 1 { return 0; }
    let n = n as isize;
    match b {
        Boundary::Nearest => i.clamp(0, n-1) as usize,
        Boundary::Reflect => { let j=i.rem_euclid(2*n); if j<n {j as usize} else {(2*n-1-j) as usize} }
        Boundary::Mirror => { let j=i.rem_euclid(2*(n-1)); if j<n {j as usize} else {(2*(n-1)-j) as usize} }
    }
}
pub fn map<T: Sync, U: Send>(a: &[T], f: impl Fn(&T)->U + Sync + Send) -> Vec<U> { a.par_iter().with_min_len(parallel_min_len()).map(f).collect() }
pub fn transpose<T: Copy+Send+Sync>(a:&[T], s:Shape)->Vec<T> {
    (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|a[(i%s.h)*s.w+i/s.h]).collect()
}
type Real=f64;
include!("dsp_core.rs");
fn scalar_convolve(src:&[f64],dst:&mut [f64],offsets:&[usize],weights:&[f64]){
    let n=dst.len();
    dst.fill(0.0);
    for (&offset,&weight) in offsets.iter().zip(weights){
        for (d,&v) in dst.iter_mut().zip(&src[offset..offset+n]){*d+=v*weight;}
    }
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx")]
unsafe fn avx_convolve(src:&[f64],dst:&mut [f64],offsets:&[usize],weights:&[f64]){
    use std::arch::x86_64::*;
    let n=dst.len();
    let mut x=0;
    // Four independent accumulators hide add latency. Each lane retains the
    // scalar left-to-right tap order; multiply and add are deliberately separate.
    while n-x>=16 {
        let mut a=_mm256_setzero_pd();
        let mut b=_mm256_setzero_pd();
        let mut c=_mm256_setzero_pd();
        let mut d=_mm256_setzero_pd();
        for (&offset,&weight) in offsets.iter().zip(weights){
            let p=src.as_ptr().add(offset+x);
            let k=_mm256_set1_pd(weight);
            a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_loadu_pd(p),k));
            b=_mm256_add_pd(b,_mm256_mul_pd(_mm256_loadu_pd(p.add(4)),k));
            c=_mm256_add_pd(c,_mm256_mul_pd(_mm256_loadu_pd(p.add(8)),k));
            d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_loadu_pd(p.add(12)),k));
        }
        let p=dst.as_mut_ptr().add(x);
        _mm256_storeu_pd(p,a);_mm256_storeu_pd(p.add(4),b);
        _mm256_storeu_pd(p.add(8),c);_mm256_storeu_pd(p.add(12),d);
        x+=16;
    }
    while n-x>=4 {
        let mut a=_mm256_setzero_pd();
        for (&offset,&weight) in offsets.iter().zip(weights){
            a=_mm256_add_pd(a,_mm256_mul_pd(_mm256_loadu_pd(src.as_ptr().add(offset+x)),_mm256_set1_pd(weight)));
        }
        _mm256_storeu_pd(dst.as_mut_ptr().add(x),a);
        x+=4;
    }
    for i in x..n {
        let mut v=0.0;
        for (&offset,&weight) in offsets.iter().zip(weights){v+=src[offset+i]*weight;}
        dst[i]=v;
    }
}
fn convolve(src:&[f64],dst:&mut [f64],offsets:&[usize],weights:&[f64]){
    assert_eq!(offsets.len(),weights.len());
    assert!(dst.len()<=src.len() && offsets.iter().all(|&o|o<=src.len()-dst.len()));
    #[cfg(target_arch="x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // Runtime feature detection and the bounds checks above cover all
        // unaligned loads and stores, including the final partial vector.
        unsafe {avx_convolve(src,dst,offsets,weights);}
        return;
    }
    scalar_convolve(src,dst,offsets,weights);
}
#[cfg(test)]
fn pal_similarity_serial_reference(
    a:&[f64],b:&[f64],c:&[f64],d:&[f64],ga:&[f64],gb:&[f64],
    s:Shape,top:usize,bottom:usize,x0:usize,x1:usize,scale:f64
)->Vec<f64>{
    assert!([a,b,c,d,ga,gb].iter().all(|v|v.len()==s.len()));
    assert!(top<=bottom&&bottom<=s.h&&x0<x1&&x0>=20&&x1+20<=s.w);
    let weights=|sigma:f64|{
        let r=(4.0*sigma+0.5) as isize;
        let mut v:Vec<_>=(-r..=r).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
        let sum:f64=v.iter().sum();for w in &mut v{*w/=sum;}v
    };
    let wy=weights(1.0);let wx=weights(5.0);
    let left=x0-20;let width=x1-x0+40;let active=x1-x0;
    let taps=wy.len();let mut ring_y=vec![0.0;taps*width];let mut ring_c=ring_y.clone();
    let mut tags=vec![usize::MAX;taps];let mut offsets=vec![0;taps];
    let horizontal:Vec<_>=(0..wx.len()).collect();
    let mut vy=vec![0.0;width];let mut vc=vy.clone();
    let mut hy=vec![0.0;active];let mut hc=hy.clone();
    let mut out=vec![0.0;s.len()];
    for r in top..bottom{
        let start=r*s.w;
        let ar=start+x0..start+x1;
        if ga[ar.clone()].iter().zip(&gb[ar.clone()]).all(|(&x,&y)|x==0.0&&y==0.0){continue}
        for (j,delta) in (-4isize..=4).enumerate(){
            let row=index(r as isize+delta,s.h,Boundary::Reflect);
            let slot=row%taps;
            if tags[slot]!=row{
                let base=row*s.w+left;
                let dst=slot*width;
                for x in 0..width{
                    ring_y[dst+x]=(a[base+x]-b[base+x]).abs();
                    ring_c[dst+x]=(c[base+x]-d[base+x]).abs();
                }
                tags[slot]=row;
            }
            offsets[j]=slot*width;
        }
        // Identical left-to-right tap order to the reference direct FIR.
        convolve(&ring_y,&mut vy,&offsets,&wy);
        convolve(&ring_c,&mut vc,&offsets,&wy);
        convolve(&vy,&mut hy,&horizontal,&wx);
        convolve(&vc,&mut hc,&horizontal,&wx);
        for (x,v) in out[ar].iter_mut().enumerate(){
            *v=(-(hy[x]/scale).powi(2)-(hc[x]/3000.0).powi(2)).exp();
        }
    }
    out
}
#[cfg(test)]
mod similarity_performance_tests {
    use super::*;
    fn scene(s:Shape)->[Vec<f64>;6] {
        std::array::from_fn(|k|(0..s.len()).map(|i|{
            if k>=4 {if (i/s.w+k)%7==0 {0.0}else{1.0}}
            else {((i*71+k*103)%40001) as f64}
        }).collect())
    }

    #[test]
    fn row_blocks_match_serial_and_reversed_pairs_exactly(){
        let s=Shape{h:73,w:97};let [a,b,c,d,ga,gb]=scene(s);
        let old=pal_similarity_serial_reference(&a,&b,&c,&d,&ga,&gb,s,3,69,20,77,1450.0);
        let new=pal_similarity_rows(&a,&b,&c,&d,&ga,&gb,s,3,69,20,77,1450.0);
        let reversed=pal_similarity_rows(&b,&a,&d,&c,&gb,&ga,s,3,69,20,77,1450.0);
        assert_eq!(new,old);
        assert_eq!(reversed,old);
    }

    #[test]
    #[ignore = "Release-mode throughput measurement"]
    fn performance_reference_similarity(){
        let s=Shape{h:313,w:1135};let [a,b,c,d,ga,gb]=scene(s);
        let pool=rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        pool.install(||{
            let mut timings=Vec::new();
            for old in [true,false] {
                let mut times=Vec::new();
                for i in 0..21 {
                    let t=std::time::Instant::now();
                    let f=if old {pal_similarity_serial_reference}else{pal_similarity_rows};
                    std::hint::black_box(f(&a,&b,&c,&d,&ga,&gb,s,23,310,185,1107,1450.0));
                    if i>0 {times.push(t.elapsed().as_secs_f64()*1000.0);}
                }
                times.sort_by(f64::total_cmp);timings.push(times[times.len()/2]);
            }
            eprintln!("Temporal pair median: reference {:.3} ms, optimized {:.3} ms, {:.2}x",timings[0],timings[1],timings[0]/timings[1]);
        });
    }
}

pub fn max_filter(a:&[f64],s:Shape,hy:usize,hx:usize)->Vec<f64>{
    let horizontal=|a:&[f64],s:Shape,r:usize| -> Vec<f64> {
        if r==0{return a.to_vec()}
        let mut out=vec![0.0;s.len()];
        out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w).with_min_len(parallel_min_len())).for_each(|(dst,row)|{
            for (x,v) in dst.iter_mut().enumerate(){
                *v=row[x.saturating_sub(r)..=(x+r).min(s.w-1)].iter().copied().fold(f64::NEG_INFINITY,f64::max);
            }
        });
        out
    };
    let a=horizontal(a,s,hx);
    if hy==0{return a}
    let mut out=vec![0.0;s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).enumerate().for_each(|(y,dst)|{
        dst.fill(f64::NEG_INFINITY);
        for r in y.saturating_sub(hy)..=(y+hy).min(s.h-1){
            for (d,&v) in dst.iter_mut().zip(&a[r*s.w..(r+1)*s.w]){*d=d.max(v);}
        }
    });
    out
}
pub fn real(a:&[u16])->Vec<f64>{map(a,|&v|v as f64)}
pub fn modulate(a:&[f64],c:&[C],s:Shape)->Vec<C>{
    let mut out=vec![C::default();s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len())
        .zip(a.par_chunks(s.w)).for_each(|(dst,row)|{
            for ((d,&v),&phase) in dst.iter_mut().zip(row).zip(c){*d=phase*v;}
        });
    out
}
pub fn env(a:&[f64],c:&[C],s:Shape,sigma:f64,b:Boundary)->Vec<C>{
    let mut out=gaussian(&modulate(a,c,s),s,sigma,false,b);
    out.par_iter_mut().with_min_len(parallel_min_len()).for_each(|v|*v=*v*2.0);
    out
}
// Row-local modulation, padding, convolution and scaling. The original
// multiply, filter and scale order is preserved for every sample.
pub fn env_fused(a:&[f64],c:&[C],s:Shape,sigma:f64,b:Boundary)->Vec<C>{
    assert_eq!(a.len(),s.len());assert_eq!(c.len(),s.w);
    if sigma<=0.0 || s.len()==0{return env(a,c,s,sigma,b)}
    let radius=(4.0*sigma+0.5) as isize;
    let r=radius as usize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum();for v in &mut weights{*v/=sum;}
    let left:Vec<_>=(-radius..0).map(|j|index(j,s.w,b)).collect();
    let right:Vec<_>=(0..radius).map(|j|index(s.w as isize+j,s.w,b)).collect();
    let mut out=vec![C::default();s.len()];
    if sigma>=8.0 && s.w>=128 && FFT_GAUSSIAN.with(Cell::get){
        let plan=gaussian_fft_plan(s.w,sigma,&weights);
        out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w))
            .for_each_init(||(vec![C::default();plan.n],vec![C::default();plan.scratch_len]),|(buf,scratch),(dst,row)|{
                for ((d,&v),&phase) in buf[r..r+s.w].iter_mut().zip(row).zip(c){*d=phase*v;}
                for (j,&i) in left.iter().enumerate(){buf[j]=buf[r+i];}
                for (j,&i) in right.iter().enumerate(){buf[r+s.w+j]=buf[r+i];}
                buf[s.w+2*r..].fill(C::default());
                plan.forward.process_with_scratch(buf,scratch);
                for (v,&k) in buf.iter_mut().zip(&plan.kernel){*v*=k;}
                plan.inverse.process_with_scratch(buf,scratch);
                for (d,&v) in dst.iter_mut().zip(&buf[r..r+s.w]){*d=v*2.0;}
            });
    }else{
        let offsets:Vec<_>=(0..weights.len()).map(|j|j*2).collect();
        out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w))
            .for_each_init(||vec![C::default();s.w+2*r],|buf,(dst,row)|{
                for ((d,&v),&phase) in buf[r..r+s.w].iter_mut().zip(row).zip(c){*d=phase*v;}
                for (j,&i) in left.iter().enumerate(){buf[j]=buf[r+i];}
                for (j,&i) in right.iter().enumerate(){buf[r+s.w+j]=buf[r+i];}
                convolve(C::lanes(buf),C::lanes_mut(dst),&offsets,&weights);
                for v in dst{*v=*v*2.0;}
            });
    }
    out
}
// Keep only the vertical FIR's modulated halo in a per-worker ring.
// Every original source row is rotated before convolution, and the output
// rotation follows it, exactly as in project(). Reflect indices are unchanged.
pub fn project_fused(a:&[C],s:Shape,mode:f64)->Vec<C>{
    assert_eq!(a.len(),s.len());
    if s.len()==0{return Vec::new()}
    let sigma=2.2_f64;
    let radius=(4.0*sigma+0.5) as isize;
    let taps=(2*radius+1) as usize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum();for v in &mut weights{*v/=sum;}
    let rot=carrier(s.h,mode);
    let mut out=vec![C::default();s.len()];
    // Blocks allow intra-field parallelism without sharing mutable scratch.
    // The usual field-worker path processes blocks serially and reuses the ring.
    let rows_per_block=32usize;
    out.par_chunks_mut(s.w*rows_per_block).with_min_len(parallel_min_len()).enumerate()
        .for_each_init(||(vec![C::default();taps*s.w],vec![usize::MAX;taps],vec![0usize;taps]),|(ring,tags,offsets),(block,dst)|{
            for (local,row) in dst.chunks_mut(s.w).enumerate(){
                let y=block*rows_per_block+local;
                for (j,d) in (-radius..=radius).enumerate(){
                    let src_y=index(y as isize+d,s.h,Boundary::Reflect);
                    let slot=src_y%taps;
                    // All reflected source indices within one window differ
                    // by at most taps-1, so distinct rows cannot collide.
                    if tags[slot]!=src_y{
                        let phase=rot[src_y];
                        for (v,&src) in ring[slot*s.w..(slot+1)*s.w].iter_mut().zip(&a[src_y*s.w..(src_y+1)*s.w]){*v=src*phase;}
                        tags[slot]=src_y;
                    }
                    offsets[j]=slot*s.w*2;
                }
                convolve(C::lanes(ring),C::lanes_mut(row),offsets,&weights);
                let phase=rot[y].conj();
                for v in row{*v=*v*phase;}
            }
        });
    out
}
#[cfg(test)]
pub fn project(a:&[C],s:Shape,mode:f64)->Vec<C>{
    let rot=carrier(s.h,mode);
    let mut modulated=vec![C::default();s.len()];
    modulated.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w))
        .zip(rot.par_iter()).for_each(|((dst,row),&phase)|{
            for (d,&v) in dst.iter_mut().zip(row){*d=v*phase;}
        });
    let mut out=gaussian(&modulated,s,2.2,true,Boundary::Reflect);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(rot.par_iter()).for_each(|(row,&phase)|{
        let phase=phase.conj();
        for v in row{*v=*v*phase;}
    });
    out
}
#[cfg(test)]
fn fft2(a:&mut [C],s:Shape,inverse:bool){
    let (row,col)=PAL_FFT_PLANNER.with(|p|{
        let mut p=p.borrow_mut();
        let row=if inverse{p.plan_fft_inverse(s.w)}else{p.plan_fft_forward(s.w)};
        let col=if inverse{p.plan_fft_inverse(s.h)}else{p.plan_fft_forward(s.h)};
        (row,col)
    });
    a.par_chunks_mut(s.w).with_min_len(parallel_min_len())
        .for_each_init(||vec![C::default();row.get_inplace_scratch_len()],|scratch,r|row.process_with_scratch(r,scratch));
    let mut t=transpose(a,s);
    t.par_chunks_mut(s.h).with_min_len(parallel_min_len())
        .for_each_init(||vec![C::default();col.get_inplace_scratch_len()],|scratch,r|col.process_with_scratch(r,scratch));
    a.copy_from_slice(&transpose(&t,s.transpose()));
}
pub(super) fn pal_notch_mask(p:Shape,fs:f64,detail:Option<&crate::crosshatch::PalBand>)->Arc<Vec<f64>>{
    PAL_NOTCH_MASKS.with(|cache|{
        let key=(p.h,p.w,fs.to_bits(),detail.map(crate::crosshatch::PalBand::mask_key));
        let mut cache=cache.borrow_mut();
        if let Some(mask)=cache.get(&key){return mask.clone()}
        let mask:Vec<f64>=(0..p.len()).map(|i|{
            let y=i/p.w;let x=i%p.w;
            let fy=y.min(p.h-y) as f64/p.h as f64;
            let fx=x.min(p.w-x) as f64*fs/p.w as f64;
            if let Some(d)=detail {
                return d.strength*(-0.5*(((fx-d.center_mhz)/d.horizontal_width_mhz).powi(d.order)+((fy-d.vertical_center)/d.vertical_width).powi(d.order))).exp();
            }
            let m1=(-0.5*((fx-1.26)/0.23).powi(2)-0.5*((fy-0.25)/0.075).powi(2)).exp();
            let m2=(-0.5*((fx-2.51)/0.24).powi(2)-0.5*((fy-0.5)/0.18).powi(2)).exp();
            1.0-(1.0-0.97*m1)*(1.0-0.97*m2)
        }).collect();
        let mask=Arc::new(mask);
        if cache.len()>=8{cache.clear();}
        cache.insert(key,mask.clone());
        mask
    })
}
#[cfg(test)]
pub fn pal_notch(a:&[f64],s:Shape,fs:f64)->Vec<f64>{
    let p=Shape{h:s.h+48,w:s.w+192};
    let mut v:Vec<_>=(0..p.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i| {
        let y=index((i/p.w) as isize-24,s.h,Boundary::Mirror);
        let x=index((i%p.w) as isize-96,s.w,Boundary::Mirror);C::new(a[y*s.w+x],0.0)
    }).collect();
    fft2(&mut v,p,false);
    let mask=pal_notch_mask(p,fs,None);
    v.par_iter_mut().with_min_len(parallel_min_len()).zip(mask.par_iter()).for_each(|(z,&weight)|*z*=weight);
    fft2(&mut v,p,true);
    (0..s.len()).into_par_iter().with_min_len(parallel_min_len()).map(|i|v[(i/s.w+24)*p.w+i%s.w+96].re/p.len() as f64).collect()
}
// For real input and a real, even 2D spectral mask, only the nonnegative
// horizontal frequencies are needed. Invert the vertical transform first,
// then reconstruct each real row's Hermitian spectrum. This is equivalent
// in exact arithmetic, but changes floating-point evaluation order.
pub(crate) fn pal_notch_packed(a:&[f64],s:Shape,fs:f64)->Vec<f64>{
    pal_notch_packed_profile(a,s,fs,None)
}
pub(crate) fn pal_detail_notch(a:&[f64],s:Shape,fs:f64,settings:&crate::crosshatch::PalBand)->Vec<f64>{
    pal_notch_packed_profile(a,s,fs,Some(settings))
}
fn pal_notch_packed_profile(a:&[f64],s:Shape,fs:f64,detail:Option<&crate::crosshatch::PalBand>)->Vec<f64>{
    packed_notch_impl(a,s,fs,detail,true)
}
fn packed_notch_impl(a:&[f64],s:Shape,fs:f64,detail:Option<&crate::crosshatch::PalBand>,prune:bool)->Vec<f64>{
    notch_reuse(a,s,fs,detail,prune,&mut NotchBuffers::default())
}
#[cfg(test)]
mod packed_notch_tests{
    use super::*;
    #[test]
    #[ignore = "Release-mode throughput measurement"]
    fn performance_reference_notch(){
        let s=Shape{h:286,w:922};
        let a:Vec<_>=(0..s.len()).map(|i|30000.0+(i*71%1000) as f64).collect();
        let pool=rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        pool.install(||{
            let mut times=[Vec::new(),Vec::new()];
            for i in 0..22 {
                for j in [i%2,1-i%2] {
                    let start=std::time::Instant::now();
                    std::hint::black_box(packed_notch_impl(&a,s,17.734375,None,j==1));
                    if i>=2 {times[j].push(start.elapsed().as_secs_f64()*1000.0);}
                }
            }
            let [old,new]=times.map(|mut v|{v.sort_by(f64::total_cmp);v[10]});
            eprintln!("Notch median: reference {old:.3} ms, optimized {new:.3} ms, {:.2}x",old/new);
        });
    }
    #[test]
    fn packed_spectrum_matches_full_notch(){
        for s in [Shape{h:11,w:31},Shape{h:12,w:32},Shape{h:286,w:922}]{
            let a:Vec<f64>=(0..s.len()).map(|i|
                30000.0+350.0*(i as f64*0.41).sin()+(i*71%1000) as f64
            ).collect();
            let reference=pal_notch(&a,s,17.734375);
            let packed=pal_notch_packed(&a,s,17.734375);
            let dense=packed_notch_impl(&a,s,17.734375,None,false);
            assert!(packed.iter().zip(dense).all(|(a,b)|a.to_bits()==b.to_bits()));
            let max=reference.iter().zip(&packed).map(|(x,y)|(x-y).abs()).fold(0.0_f64,f64::max);
            assert!(max<1e-6,"Packed spectrum error: {max}");
            assert!(reference.iter().any(|v|v.abs()>1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent direct convolution for numerical verification.
    fn reference_gaussian<T>(a:&[T], s:Shape, sigma:f64, vertical:bool, b:Boundary)->Vec<T>
where T: Copy+Default+Send+Sync+Add<Output=T>+Mul<f64,Output=T> {
    if sigma<=0.0 {return a.to_vec()}
    if vertical {return transpose(&reference_gaussian(&transpose(a,s),s.transpose(),sigma,false,b),s.transpose())}
    let radius=(4.0*sigma+0.5) as isize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum(); for v in &mut weights {*v/=sum;}
    let r=radius as usize;
    let lookup:Vec<Vec<usize>>=(0..s.w).map(|x|{
        if x>=r && x+r<s.w {Vec::new()} else {(-radius..=radius).map(|j|index(x as isize+j,s.w,b)).collect()}
    }).collect();
    let mut out=vec![T::default();s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w).with_min_len(parallel_min_len())).for_each(|(dst,row)| {
        for (x,v) in dst.iter_mut().enumerate() {
            let mut sum=T::default();
            if x>=r && x+r<s.w {
                // Contiguous taps in the interior; identical left-to-right
                // accumulation, without indirect indexing for every tap.
                for (&sample,&k) in row[x-r..=x+r].iter().zip(&weights) {sum=sum+sample*k;}
            } else {
                for (&i,&k) in lookup[x].iter().zip(&weights) {sum=sum+row[i]*k;}
            }
            *v=sum;
        }
    }); out
}

    #[test] fn gaussian_matches_reference(){
        for s in [Shape{h:9,w:7},Shape{h:19,w:41},Shape{h:23,w:173}]{
            let real:Vec<_>=(0..s.len()).map(|i|((i*73%997) as f64-498.0)/13.0).collect();
            let complex:Vec<_>=real.iter().enumerate().map(|(i,&v)|C::new(v,real[(i*7+1)%real.len()])).collect();
            for sigma in [0.65,2.2,17.0]{
                for b in [Boundary::Reflect,Boundary::Nearest,Boundary::Mirror]{
                    for vertical in [false,true]{
                        let x=gaussian(&real,s,sigma,vertical,b);
                        let y=reference_gaussian(&real,s,sigma,vertical,b);
                        assert!(x.iter().zip(y).all(|(a,b)|a.to_bits()==b.to_bits()));
                        let x=gaussian(&complex,s,sigma,vertical,b);
                        let y=reference_gaussian(&complex,s,sigma,vertical,b);
                        assert!(x.iter().zip(y).all(|(a,b)|a.re.to_bits()==b.re.to_bits()&&a.im.to_bits()==b.im.to_bits()));
                    }
                }
            }
        }
    }
    #[test] fn fused_rows_match_original(){
        for s in [Shape{h:7,w:13},Shape{h:35,w:173},Shape{h:67,w:910}]{
            let a:Vec<_>=(0..s.len()).map(|i|(i*7919%65536) as f64-32768.0).collect();
            let carr=carrier(s.w,40.0/s.w as f64);
            for fft in [false,true]{
                with_fft_gaussian(fft,||{
                        for sigma in [0.65,6.0,11.0,12.0]{
                            for b in [Boundary::Reflect,Boundary::Nearest,Boundary::Mirror]{
                                let expected=env(&a,&carr,s,sigma,b);
                                let actual=env_fused(&a,&carr,s,sigma,b);
                                assert_eq!(expected,actual);
                                for mode in [0.0,0.25,-0.25,0.5]{
                                    assert_eq!(project(&expected,s,mode),project_fused(&expected,s,mode));
                                }
                            }
                        }
                });
            }
        }
    }
    #[test] fn fft_gaussian_matches_fir(){
        for s in [Shape{h:3,w:128},Shape{h:5,w:910},Shape{h:3,w:1135}]{
            let real:Vec<_>=(0..s.len()).map(|i|((i*7919%65536) as f64-32768.0)).collect();
            let complex:Vec<_>=real.iter().enumerate().map(|(i,&v)|C::new(v,real[(i*7+1)%real.len()])).collect();
            for sigma in [8.0,11.0,12.0,14.0,15.0,17.0,19.0]{
                for b in [Boundary::Reflect,Boundary::Nearest,Boundary::Mirror]{
                    let a=gaussian(&real,s,sigma,false,b);
                    let z=with_fft_gaussian(true,||gaussian(&real,s,sigma,false,b));
                    assert!(a.iter().zip(z).all(|(a,b)|(a-b).abs()<1e-8));
                    let a=gaussian(&complex,s,sigma,false,b);
                    let z=with_fft_gaussian(true,||gaussian(&complex,s,sigma,false,b));
                    assert!(a.iter().zip(z).all(|(a,b)|(*a-b).norm()<1e-8));
                }
            }
        }
        // Verify that the scoped FFT setting is restored.
        assert!(!FFT_GAUSSIAN.with(Cell::get));
    }
    #[test] fn rowwise_phase_matches_reference(){
        let s=Shape{h:19,w:41};
        let a:Vec<_>=(0..s.len()).map(|i|((i*73%997) as f64-498.0)/13.0).collect();
        let c=carrier(s.w,0.25);
        let expected:Vec<_>=a.iter().enumerate().map(|(i,&v)|c[i%s.w]*v).collect();
        assert_eq!(modulate(&a,&c,s),expected);
        for mode in [0.0,0.25,-0.25,0.5]{
            let rot=carrier(s.h,mode);
            let rotated:Vec<_>=expected.iter().enumerate().map(|(i,v)|*v*rot[i/s.w]).collect();
            let projected:Vec<_>=reference_gaussian(&rotated,s,2.2,true,Boundary::Reflect).into_iter()
                .enumerate().map(|(i,v)|v*rot[i/s.w].conj()).collect();
            assert_eq!(project(&expected,s,mode),projected);
        }
    }
    #[test] fn scalar_convolution_matches_dispatch(){
        let src:Vec<_>=(0..173).map(|i|((i*23%71) as f64-35.0)/9.0).collect();
        let offsets=[0,5,10,19,37];
        let weights=[0.1,0.2,0.4,0.2,0.1];
        for n in [1,3,4,7,15,16,19,32,63,119]{
            let mut a=vec![0.0;n];let mut b=vec![0.0;n];
            scalar_convolve(&src,&mut a,&offsets,&weights);
            convolve(&src,&mut b,&offsets,&weights);
            assert!(a.iter().zip(b).all(|(x,y)|x.to_bits()==y.to_bits()));
        }
    }
    #[test] fn max_filter_matches_reference(){
        let s=Shape{h:19,w:41};
        let a:Vec<_>=(0..s.len()).map(|i|((i*73%997) as f64-498.0)/13.0).collect();
        for (hy,hx) in [(0,0),(0,20),(1,4),(2,0),(25,50)]{
            let expected:Vec<_>=(0..s.len()).map(|i|{
                let y=i/s.w;let x=i%s.w;
                let mut best=f64::NEG_INFINITY;
                for r in y.saturating_sub(hy)..=(y+hy).min(s.h-1){
                    for c in x.saturating_sub(hx)..=(x+hx).min(s.w-1){best=best.max(a[r*s.w+c]);}
                }
                best
            }).collect();
            assert_eq!(max_filter(&a,s,hy,hx),expected);
        }
    }

    #[test] fn boundaries(){assert_eq!(index(-1,5,Boundary::Reflect),0);assert_eq!(index(-1,5,Boundary::Mirror),1);assert_eq!(index(5,5,Boundary::Reflect),4);}
    #[test] fn constant_gauss(){let a=vec![42.0;30];let b=blur(&a,Shape{h:5,w:6},2.2,12.0,Boundary::Reflect);assert!(b.iter().all(|v|(v-42.0).abs()<1e-10));}
    #[test] fn phase_projection(){let s=Shape{h:48,w:4};let c=carrier(s.h,-0.25);let a:Vec<_>=(0..s.len()).map(|i|c[i/s.w]).collect();let p=project(&a,s,0.25);assert!((p[20*s.w]-a[20*s.w]).norm()<1e-10);}
}
