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
// Both supported sample types are represented as independent f64 lanes.
pub trait GaussianSample: Copy + Default + Send + Sync + Add<Output=Self> + Mul<f64,Output=Self> {
    const LANES: usize;
    fn lanes(a: &[Self]) -> &[f64];
    fn lanes_mut(a: &mut [Self]) -> &mut [f64];
    fn to_complex(self)->C;
    fn from_complex(v:C)->Self;
}
impl GaussianSample for f64 {
    const LANES: usize=1;
    fn lanes(a:&[Self])->&[f64]{a}
    fn lanes_mut(a:&mut [Self])->&mut [f64]{a}
    fn to_complex(self)->C{C::new(self,0.0)}
    fn from_complex(v:C)->Self{v.re}
}
impl GaussianSample for C {
    const LANES: usize=2;
    fn to_complex(self)->C{self}
    fn from_complex(v:C)->Self{v}
    fn lanes(a:&[Self])->&[f64]{
        // Complex<f64> is repr(C), with two consecutive f64 fields, re and im.
        // The returned slice borrows exactly the initialized input storage.
        unsafe {std::slice::from_raw_parts(a.as_ptr().cast::<f64>(),a.len()*2)}
    }
    fn lanes_mut(a:&mut [Self])->&mut [f64]{
        // The exclusive borrow covers both components of every complex sample.
        unsafe {std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<f64>(),a.len()*2)}
    }
}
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
// Frequency-domain evaluation of the same finite, normalized Gaussian FIR.
// The padded row contains all samples needed by the valid central outputs.
// Circular convolution cannot wrap into that central interval.
struct GaussianFftPlan{
    n:usize,
    forward:Arc<dyn Fft<f64>>,
    inverse:Arc<dyn Fft<f64>>,
    kernel:Vec<C>,
    scratch_len:usize,
}
fn smooth_fft_len(min:usize)->usize{
    (min..).find(|&n|{
        let mut v=n;
        for p in [2,3,5]{while v%p==0{v/=p;}}
        v==1
    }).expect("positive FFT length")
}
fn gaussian_fft_plan(w:usize,sigma:f64,weights:&[f64])->Arc<GaussianFftPlan>{
    GAUSSIAN_PLANS.with(|cache|{
        let key=(w,sigma.to_bits());
        let mut cache=cache.borrow_mut();
        if let Some(plan)=cache.get(&key){return plan.clone()}
        let r=weights.len()/2;
        let n=smooth_fft_len(w+2*r);
        let mut planner=FftPlanner::<f64>::new();
        let forward=planner.plan_fft_forward(n);
        let inverse=planner.plan_fft_inverse(n);
        let scratch_len=forward.get_inplace_scratch_len().max(inverse.get_inplace_scratch_len());
        let mut kernel=vec![C::default();n];
        for (i,&weight) in weights.iter().enumerate(){
            // The direct kernel correlates with taps at offsets i-r.
            // Reversing offsets expresses that operation as convolution.
            let k=(r as isize-i as isize).rem_euclid(n as isize) as usize;
            kernel[k]=C::new(weight,0.0);
        }
        let mut scratch=vec![C::default();scratch_len];
        forward.process_with_scratch(&mut kernel,&mut scratch);
        for v in &mut kernel{*v/=n as f64;}
        let plan=Arc::new(GaussianFftPlan{n,forward,inverse,kernel,scratch_len});
        // Only a handful of fixed filter widths/sigmas are used by the engine.
        // Keep the cache bounded even for internal tests with other geometries.
        if cache.len()>=32{cache.clear();}
        cache.insert(key,plan.clone());
        plan
    })
}
fn gaussian_fft<T:GaussianSample>(a:&[T],s:Shape,sigma:f64,b:Boundary,weights:&[f64])->Vec<T>{
    let plan=gaussian_fft_plan(s.w,sigma,weights);
    let r=weights.len()/2;
    let left:Vec<_>=(0..r).map(|i|index(i as isize-r as isize,s.w,b)).collect();
    let right:Vec<_>=(0..r).map(|i|index(s.w as isize+i as isize,s.w,b)).collect();
    let mut out=vec![T::default();s.len()];
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(a.par_chunks(s.w))
        .for_each_init(||(vec![C::default();plan.n],vec![C::default();plan.scratch_len]),|(buf,scratch),(dst,row)|{
            for (d,&i) in buf[..r].iter_mut().zip(&left){*d=row[i].to_complex();}
            for (d,&v) in buf[r..r+s.w].iter_mut().zip(row){*d=v.to_complex();}
            for (d,&i) in buf[r+s.w..s.w+2*r].iter_mut().zip(&right){*d=row[i].to_complex();}
            buf[s.w+2*r..].fill(C::default());
            plan.forward.process_with_scratch(buf,scratch);
            for (v,&k) in buf.iter_mut().zip(&plan.kernel){*v*=k;}
            plan.inverse.process_with_scratch(buf,scratch);
            for (d,&v) in dst.iter_mut().zip(&buf[r..r+s.w]){*d=T::from_complex(v);}
        });
    out
}
// A reusable horizontal complex Gaussian filter for row-local PAL processing.
// The FIR/FFT selection, coefficients, padding and operation order match
// gaussian() exactly. Scratch is private to each Rayon work item.
// Two modulated Gaussian envelopes of the same real row. Share the
// forward FFT of the unmodulated row. For interior samples,
 // G*(x*c) = c*(x*(G*c_offset)); the reflected modulation at the
 // boundaries is evaluated directly using the original carrier.
pub(crate) struct MultiEnvelopePlan<const B:usize>{
    width:usize,n:usize,forward:Arc<dyn Fft<f64>>,inverse:Arc<dyn Fft<f64>>,
    kernels:[Vec<C>;B],weights:[Vec<f64>;B],carriers:[Vec<C>;B],scratch_len:usize,
    left_tail:[Vec<f64>;B],right_tail:[Vec<f64>;B],
}
pub(crate) struct MultiEnvelopeScratch{spectrum:Vec<C>,work:Vec<C>,fft:Vec<C>}
impl<const B:usize> MultiEnvelopePlan<B>{
    pub(crate) fn new(width:usize,bands:[(f64,f64);B])->Self{
        let weights=bands.map(|(_,sigma)|{
            let r=(4.0*sigma+0.5) as isize;
            let mut w:Vec<_>=(-r..=r).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
            let sum:f64=w.iter().sum();for v in &mut w{*v/=sum;}w
        });
        let radius=weights.iter().map(|w|w.len()/2).max().unwrap();
        let n=smooth_fft_len(width+2*radius);
        let (forward,inverse)=PAL_FFT_PLANNER.with(|planner|{
            let mut p=planner.borrow_mut();
            (p.plan_fft_forward(n),p.plan_fft_inverse(n))
        });
        let scratch_len=forward.get_inplace_scratch_len().max(inverse.get_inplace_scratch_len());
        let mut scratch=vec![C::default();scratch_len];
        let kernels=std::array::from_fn(|b|{
            let mut k=vec![C::default();n];
            let r=weights[b].len()/2;
            for (i,&w) in weights[b].iter().enumerate(){
                let j=i as isize-r as isize;
                let phase=C::from_polar(1.0,-std::f64::consts::TAU*bands[b].0*j as f64);
                k[(-j).rem_euclid(n as isize) as usize]=phase*w;
            }
            forward.process_with_scratch(&mut k,&mut scratch);
            for v in &mut k{*v/=n as f64;}k
        });
        let carriers=bands.map(|(cycles,_)|carrier(width,cycles));
        let left_tail=std::array::from_fn(|b|{let r=weights[b].len()/2;(0..r).map(|x|weights[b][..r-x].iter().sum()).collect()});
        let right_tail=std::array::from_fn(|b|{let r=weights[b].len()/2;(0..r).map(|x|weights[b][r+x+1..].iter().sum()).collect()});
        Self{width,n,forward,inverse,kernels,weights,carriers,scratch_len,left_tail,right_tail}
    }
    pub(crate) fn scratch(&self)->MultiEnvelopeScratch{
        MultiEnvelopeScratch{spectrum:vec![C::default();self.n],work:vec![C::default();self.n],fft:vec![C::default();self.scratch_len]}
    }
    pub(crate) fn forward_row(&self,row:&[f64],s:&mut MultiEnvelopeScratch){
        assert_eq!(row.len(),self.width);
        for (z,&v) in s.spectrum[..self.width].iter_mut().zip(row){*z=C::new(v,0.0);}
        s.spectrum[self.width..].fill(C::default());
        self.forward.process_with_scratch(&mut s.spectrum,&mut s.fft);
    }
    // Nearest extension of the *modulated* input. Zero-padded FFT gives
    // the in-range contribution; missing taps multiply the constant
    // complex endpoint. Precomputed sums avoid a direct FIR at edges.
    // Return the unscaled Gaussian result, as ComplexRowFilter::apply.
    pub(crate) fn nearest_band(&self,band:usize,row:&[f64],dst:&mut[C],x0:usize,x1:usize,s:&mut MultiEnvelopeScratch){
        assert_eq!(row.len(),self.width);assert_eq!(dst.len(),self.width);
        assert!(band<B&&x0<=x1&&x1<=self.width);
        for ((v,&x),&k) in s.work.iter_mut().zip(&s.spectrum).zip(&self.kernels[band]){*v=x*k;}
        self.inverse.process_with_scratch(&mut s.work,&mut s.fft);
        let carr=&self.carriers[band];
        let left=carr[0]*row[0];let right=carr[self.width-1]*row[self.width-1];
        for x in x0..x1{
            let mut v=s.work[x]*carr[x];
            if let Some(&w)=self.left_tail[band].get(x){v+=left*w;}
            if let Some(&w)=self.right_tail[band].get(self.width-1-x){v+=right*w;}
            dst[x]=v;
        }
    }
}
// Combine reflected real high-pass and two finite modulated Gaussian
// filters into two transfer functions. Reflecting the real high-pass
// is equivalent to filtering the even extension of the input. The
// modulation does not commute with reflection, so explicitly correct
// the small set of boundary taps for which the carrier is reflected.
pub(crate) struct CombinedTemporalPlan{
    width:usize,x0:usize,x1:usize,pad:usize,n:usize,
    forward:Arc<dyn Fft<f64>>,inverse:Arc<dyn Fft<f64>>,
    kernels:[Vec<C>;2],carriers:[Vec<C>;2],
    extension:Vec<usize>,low_weights:Vec<f64>,
    edge_points:Vec<(usize,Vec<usize>)>,
    edge_terms:[Vec<(usize,Vec<(usize,C)>)>;2],
    scratch_len:usize,
}
pub(crate) struct CombinedTemporalScratch{
    spectrum:Vec<C>,work:Vec<C>,fft:Vec<C>,edge_hp:Vec<f64>,
}
impl CombinedTemporalPlan{
    pub(crate) fn new(width:usize,x0:usize,x1:usize,bands:[(f64,f64);2])->Self{
        assert!(width>0&&x0<=x1&&x1<=width);
        let gaussian_weights=|sigma:f64|{
            let r=(4.0*sigma+0.5) as isize;
            let mut w:Vec<_>=(-r..=r).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
            let sum:f64=w.iter().sum();for v in &mut w{*v/=sum;}w
        };
        let low_weights=gaussian_weights(18.0);
        let lr=low_weights.len()/2;
        let weights=bands.map(|(_,sigma)|gaussian_weights(sigma));
        let pad=lr+weights.iter().map(|w|w.len()/2).max().unwrap();
        let n=smooth_fft_len(width+2*pad);
        let (forward,inverse)=PAL_FFT_PLANNER.with(|planner|{
            let mut p=planner.borrow_mut();
            (p.plan_fft_forward(n),p.plan_fft_inverse(n))
        });
        let scratch_len=forward.get_inplace_scratch_len().max(inverse.get_inplace_scratch_len());
        let mut scratch=vec![C::default();scratch_len];
        let mut low=vec![C::default();n];
        for (i,&w) in low_weights.iter().enumerate(){
            low[(lr as isize-i as isize).rem_euclid(n as isize) as usize]=C::new(w,0.0);
        }
        forward.process_with_scratch(&mut low,&mut scratch);
        let kernels=std::array::from_fn(|b|{
            let mut k=vec![C::default();n];
            let r=weights[b].len()/2;
            for (i,&w) in weights[b].iter().enumerate(){
                let j=i as isize-r as isize;
                k[(-j).rem_euclid(n as isize) as usize]=C::from_polar(w,-std::f64::consts::TAU*bands[b].0*j as f64);
            }
            forward.process_with_scratch(&mut k,&mut scratch);
            for (v,&l) in k.iter_mut().zip(&low){*v=*v*(C::new(1.0,0.0)-l)/n as f64;}
            k
        });
        let carriers=bands.map(|(cycles,_)|carrier(width,cycles));
        let extension=(- (pad as isize)..(width+pad) as isize).map(|i|index(i,width,Boundary::Reflect)).collect();
        let mut edge_points=Vec::new();
        let mut slots=vec![usize::MAX;width];
        let edge_terms=std::array::from_fn(|b|{
            let r=weights[b].len()/2;
            let mut result=Vec::new();
            for x in x0..x1{
                if x>=r&&x+r<width{continue}
                let mut terms=Vec::new();
                for (i,&w) in weights[b].iter().enumerate(){
                    let j=x as isize+i as isize-r as isize;
                    if j>=0&&j<width as isize{continue}
                    let p=index(j,width,Boundary::Reflect);
                    if slots[p]==usize::MAX{
                        slots[p]=edge_points.len();
                        let indices=(- (lr as isize)..=lr as isize).map(|k|index(p as isize+k,width,Boundary::Reflect)).collect();
                        edge_points.push((p,indices));
                    }
                    let unreflected=C::from_polar(1.0,-std::f64::consts::TAU*bands[b].0*j as f64);
                    terms.push((slots[p],(carriers[b][p]-unreflected)*w));
                }
                result.push((x,terms));
            }
            result
        });
        Self{width,x0,x1,pad,n,forward,inverse,kernels,carriers,extension,low_weights,edge_points,edge_terms,scratch_len}
    }
    pub(crate) fn scratch(&self)->CombinedTemporalScratch{
        CombinedTemporalScratch{spectrum:vec![C::default();self.n],work:vec![C::default();self.n],
            fft:vec![C::default();self.scratch_len],edge_hp:vec![0.0;self.edge_points.len()]}
    }
    pub(crate) fn apply(&self,row:&[f64],a:&mut[C],b:&mut[C],s:&mut CombinedTemporalScratch){
        assert_eq!(row.len(),self.width);assert_eq!(a.len(),self.width);assert_eq!(b.len(),self.width);
        for (v,&i) in s.spectrum.iter_mut().zip(&self.extension){*v=C::new(row[i],0.0);}
        s.spectrum[self.extension.len()..].fill(C::default());
        self.forward.process_with_scratch(&mut s.spectrum,&mut s.fft);
        for (v,(p,indices)) in s.edge_hp.iter_mut().zip(&self.edge_points){
            let mut low=0.0;
            for (&i,&w) in indices.iter().zip(&self.low_weights){low+=row[i]*w;}
            *v=row[*p]-low;
        }
        for (band,dst) in [a,b].into_iter().enumerate(){
            for ((v,&x),&k) in s.work.iter_mut().zip(&s.spectrum).zip(&self.kernels[band]){*v=x*k;}
            self.inverse.process_with_scratch(&mut s.work,&mut s.fft);
            let carr=&self.carriers[band];
            for x in self.x0..self.x1{dst[x]=(s.work[self.pad+x]*carr[x])*2.0;}
            for (x,terms) in &self.edge_terms[band]{
                let mut correction=C::default();
                for &(i,k) in terms{correction+=k*s.edge_hp[i];}
                dst[*x]+=correction*2.0;
            }
        }
    }
}
pub(crate) struct ComplexRowFilter {
    width:usize,radius:usize,weights:Vec<f64>,offsets:Vec<usize>,
    left:Vec<usize>,right:Vec<usize>,plan:Option<Arc<GaussianFftPlan>>,
}
pub(crate) struct ComplexRowScratch {buf:Vec<C>,fft:Vec<C>}
impl ComplexRowFilter {
    pub(crate) fn new(width:usize,sigma:f64,b:Boundary)->Self{
        Self::new_impl(width,sigma,b,false)
    }
    pub(crate) fn new_fft(width:usize,sigma:f64,b:Boundary)->Self{
        Self::new_impl(width,sigma,b,true)
    }
    fn new_impl(width:usize,sigma:f64,b:Boundary,force_fft:bool)->Self{
        assert!(width>0&&sigma>0.0);
        let radius=(4.0*sigma+0.5) as isize;
        let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
        let sum:f64=weights.iter().sum();for v in &mut weights{*v/=sum;}
        let plan=if force_fft||(sigma>=8.0&&width>=128&&FFT_GAUSSIAN.with(Cell::get)){
            Some(gaussian_fft_plan(width,sigma,&weights))
        }else{None};
        let left=(-radius..0).map(|j|index(j,width,b)).collect();
        let right=(0..radius).map(|j|index(width as isize+j,width,b)).collect();
        let offsets=(0..weights.len()).map(|j|j*2).collect();
        Self{width,radius:radius as usize,weights,offsets,left,right,plan}
    }
    pub(crate) fn scratch(&self)->ComplexRowScratch{
        let n=self.plan.as_ref().map_or(self.width+2*self.radius,|p|p.n);
        let fft=self.plan.as_ref().map_or(0,|p|p.scratch_len);
        ComplexRowScratch{buf:vec![C::default();n],fft:vec![C::default();fft]}
    }
    pub(crate) fn apply(&self,row:&[C],dst:&mut[C],scratch:&mut ComplexRowScratch){
        let w=self.width;let r=self.radius;
        assert_eq!(row.len(),w);assert_eq!(dst.len(),w);
        let buf=&mut scratch.buf;
        buf[r..r+w].copy_from_slice(row);
        for (d,&i) in buf[..r].iter_mut().zip(&self.left){*d=row[i];}
        for (d,&i) in buf[r+w..w+2*r].iter_mut().zip(&self.right){*d=row[i];}
        if let Some(p)=&self.plan{
            buf[w+2*r..].fill(C::default());
            p.forward.process_with_scratch(buf,&mut scratch.fft);
            for (v,&k) in buf.iter_mut().zip(&p.kernel){*v*=k;}
            p.inverse.process_with_scratch(buf,&mut scratch.fft);
            dst.copy_from_slice(&buf[r..r+w]);
        }else{
            convolve(C::lanes(buf),C::lanes_mut(dst),&self.offsets,&self.weights);
        }
    }
}
pub fn gaussian<T:GaussianSample>(a:&[T],s:Shape,sigma:f64,vertical:bool,b:Boundary)->Vec<T>{
    assert_eq!(a.len(),s.len());
    if sigma<=0.0 || s.len()==0 {return a.to_vec()}
    let radius=(4.0*sigma+0.5) as isize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum();for v in &mut weights{*v/=sum;}
    if !vertical && sigma>=8.0 && s.w>=128 && FFT_GAUSSIAN.with(Cell::get){
        return gaussian_fft(a,s,sigma,b,&weights);
    }
    fir_into(a,s,b,vertical,&weights,Vec::new())
}
// Reuse a full field when both passes overwrite every destination sample.
pub(super) fn real_fir_into(a:&[f64],s:Shape,sigma:f64,vertical:bool,dst:Vec<f64>)->Vec<f64>{
    assert_eq!(a.len(),s.len());
    assert!(sigma>0.0 && sigma<8.0);
    let radius=(4.0*sigma+0.5) as isize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as f64/sigma).powi(2)).exp()).collect();
    let sum:f64=weights.iter().sum();for v in &mut weights{*v/=sum;}
    fir_into(a,s,Boundary::Reflect,vertical,&weights,dst)
}
fn fir_into<T:GaussianSample>(a:&[T],s:Shape,b:Boundary,vertical:bool,weights:&[f64],mut out:Vec<T>)->Vec<T>{
    let r=weights.len()/2;
    let radius=r as isize;
    out.resize(s.len(),T::default());
    if vertical {
        // Read contiguous row segments directly, avoiding two full transposes.
        // Reflected/nearest/mirrored indices retain the original tap order.
        let offsets:Vec<Vec<usize>>=(0..s.h).map(|y|(-radius..=radius).map(|j|index(y as isize+j,s.h,b)*s.w*T::LANES).collect()).collect();
        let src=T::lanes(a);
        out.par_chunks_mut(s.w).with_min_len(parallel_min_len()).zip(offsets.par_iter().with_min_len(parallel_min_len())).for_each(|(dst,offsets)|{
            convolve(src,T::lanes_mut(dst),offsets,&weights);
        });
    }else{
        // Pad each row once, then use the same SIMD kernel for every output
        // sample, including the boundary. All taps retain their original order.
        let left:Vec<_>=(-radius..0).map(|j|index(j,s.w,b)).collect();
        let right:Vec<_>=(0..radius).map(|j|index(s.w as isize+j,s.w,b)).collect();
        let offsets:Vec<_>=(0..weights.len()).map(|j|j*T::LANES).collect();
        out.par_chunks_mut(s.w).with_min_len(parallel_min_len())
            .zip(a.par_chunks(s.w).with_min_len(parallel_min_len()))
            .for_each_init(||vec![T::default();s.w+2*r],|padded,(dst,row)|{
                for (d,&i) in padded[..r].iter_mut().zip(&left){*d=row[i];}
                padded[r..r+s.w].copy_from_slice(row);
                for (d,&i) in padded[r+s.w..].iter_mut().zip(&right){*d=row[i];}
                convolve(T::lanes(padded),T::lanes_mut(dst),&offsets,&weights);
            });
    }
    out
}
pub fn blur<T:GaussianSample>(a:&[T],s:Shape,sy:f64,sx:f64,b:Boundary)->Vec<T>{
    gaussian(&gaussian(a,s,sy,true,b),s,sx,false,b)
}
// Exact separable Gaussian of absolute luma/chroma differences, followed
// by the PAL temporal similarity. Keep only the vertical tap halo and
// the horizontal context of the active interval. The PAL geometry has
// sufficient real samples on both sides, so horizontal reflection never
// enters the requested output interval.
pub(crate) fn pal_similarity_rows(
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
    let taps=wy.len();
    let horizontal:Vec<_>=(0..wx.len()).collect();
    let mut out=vec![0.0;s.len()];
    let rows_per_block=16;
    out.par_chunks_mut(rows_per_block*s.w).with_min_len(parallel_min_len()).enumerate()
        .for_each_init(||{
            let ring_y=vec![0.0;taps*width];let ring_c=ring_y.clone();
            let vy=vec![0.0;width];let vc=vy.clone();
            let hy=vec![0.0;active];let hc=hy.clone();
            (ring_y,ring_c,vec![usize::MAX;taps],vec![0;taps],vy,vc,hy,hc)
        },|(ring_y,ring_c,tags,offsets,vy,vc,hy,hc),(block,dst)|{
            tags.fill(usize::MAX);
            for (local,row_out) in dst.chunks_mut(s.w).enumerate(){
                let r=block*rows_per_block+local;
                if r<top||r>=bottom{continue}
                let ar=r*s.w+x0..r*s.w+x1;
                if ga[ar.clone()].iter().zip(&gb[ar]).all(|(&x,&y)|x==0.0&&y==0.0){continue}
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
                // Independent blocks reproduce the same taps and arithmetic.
                convolve(ring_y,vy,offsets,&wy);
                convolve(ring_c,vc,offsets,&wy);
                convolve(vy,hy,&horizontal,&wx);
                convolve(vc,hc,&horizontal,&wx);
                for (x,v) in row_out[x0..x1].iter_mut().enumerate(){
                    *v=(-(hy[x]/scale).powi(2)-(hc[x]/3000.0).powi(2)).exp();
                }
            }
        });
    out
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
pub fn smooth(v:f64)->f64 {let v=v.clamp(0.0,1.0); v*v*(3.0-2.0*v)}
pub fn u16_round(v:f64)->u16 {v.clamp(0.0,65535.0).round_ties_even() as u16}
pub fn real(a:&[u16])->Vec<f64>{map(a,|&v|v as f64)}
pub fn carrier(n:usize,cycles:f64)->Vec<C>{(0..n).map(|i|C::from_polar(1.0,-std::f64::consts::TAU*cycles*i as f64)).collect()}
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
fn pal_notch_mask(p:Shape,fs:f64,detail:Option<&crate::crosshatch::PalBand>)->Arc<Vec<f64>>{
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
#[derive(Default)]
pub(super) struct NotchBuffers { spectrum:Vec<C>,columns:Vec<C>,pub(super) output:Vec<f64> }
fn tiled_transpose(src:&[C],dst:&mut [C],s:Shape){
    assert_eq!(src.len(),s.len());
    assert_eq!(dst.len(),s.len());
    dst.par_chunks_mut(12*s.h).with_min_len(parallel_min_len()).enumerate().for_each(|(tile,block)|{
        let x=tile*12;
        for (y,row) in src.chunks_exact(s.w).enumerate(){
            for (col,&v) in block.chunks_exact_mut(s.h).zip(&row[x..]){col[y]=v;}
        }
    });
}
pub(super) fn notch_reuse(a:&[f64],s:Shape,fs:f64,detail:Option<&crate::crosshatch::PalBand>,prune:bool,buf:&mut NotchBuffers)->Vec<f64>{
    assert_eq!(a.len(),s.len());
    let p=Shape{h:s.h+48,w:s.w+192};
    let mask=pal_notch_mask(p,fs,detail);
    // Drop only the trailing bins with exactly zero gain at every vertical
    // frequency. Preserve the full FFT lengths and all nonzero coefficients.
    let full_half=p.w/2+1;
    let half=if prune {
        mask.chunks_exact(p.w).map(|row|
            row[..full_half].iter().rposition(|&v|v!=0.0).map_or(0,|x|x+1)
        ).max().unwrap_or(0)
    }else{full_half};
    if half==0{return vec![0.0;s.len()]}
    let hs=Shape{h:p.h,w:half};
    let (rf,ri,cf,ci)=PAL_FFT_PLANNER.with(|planner|{
        let mut planner=planner.borrow_mut();
        (planner.plan_fft_forward(p.w),planner.plan_fft_inverse(p.w),
         planner.plan_fft_forward(p.h),planner.plan_fft_inverse(p.h))
    });
    let x_indices:Vec<_>=(0..p.w).map(|x|index(x as isize-96,s.w,Boundary::Mirror)).collect();
    let spectrum=&mut buf.spectrum; spectrum.resize(hs.len(),C::default());
    {
        // Pack two independent real rows into a complex FFT. Recover
        // their positive-frequency spectra via conjugate symmetry.
        spectrum.par_chunks_mut(2*half).with_min_len(parallel_min_len().max(4)).enumerate()
            .for_each_init(||(vec![C::default();p.w],vec![C::default();rf.get_inplace_scratch_len()]),|(row,scratch),(pair,dst)|{
                let y=pair*2;
                let sy=index(y as isize-24,s.h,Boundary::Mirror);
                let first=&a[sy*s.w..(sy+1)*s.w];
                let (da,db)=dst.split_at_mut(half);
                if db.is_empty(){
                    for (v,&x) in row.iter_mut().zip(&x_indices){*v=C::new(first[x],0.0);}
                    rf.process_with_scratch(row,scratch);
                    da.copy_from_slice(&row[..half]);
                    return;
                }
                let sy=index(y as isize+1-24,s.h,Boundary::Mirror);
                // The input slice for the second row comes from the full
                // source, not the first row's slice.
                let b=&a[sy*s.w..(sy+1)*s.w];
                for (v,&x) in row.iter_mut().zip(&x_indices){*v=C::new(first[x],b[x]);}
                rf.process_with_scratch(row,scratch);
                for k in 0..half{
                    let z=row[k];let q=row[(p.w-k)%p.w].conj();
                    da[k]=(z+q)*0.5;
                    let d=(z-q)*0.5;
                    db[k]=C::new(d.im,-d.re);
                }
            });
    }
    let columns=&mut buf.columns; columns.resize(hs.len(),C::default());
    tiled_transpose(spectrum,columns,hs);
    let scratch_len=cf.get_inplace_scratch_len().max(ci.get_inplace_scratch_len());
    columns.par_chunks_mut(p.h).with_min_len(parallel_min_len().max(4)).enumerate()
        .for_each_init(||vec![C::default();scratch_len],|scratch,(x,col)|{
            cf.process_with_scratch(col,scratch);
            for (y,v) in col.iter_mut().enumerate(){*v*=mask[y*p.w+x];}
            ci.process_with_scratch(col,scratch);
        });
    tiled_transpose(columns,spectrum,hs.transpose());
    let mut out=std::mem::take(&mut buf.output);out.resize(s.len(),0.0);
    // Only the unpadded output rows need the final horizontal inverse.
    {
        // Recombine two Hermitian spectra as A + iB, then recover the
        // two real spatial rows from one inverse transform.
        out.par_chunks_mut(2*s.w).with_min_len(parallel_min_len().max(4)).enumerate()
            .for_each_init(||(vec![C::default();p.w],vec![C::default();ri.get_inplace_scratch_len()]),|(row,scratch),(pair,dst)|{
                let y=2*pair+24;
                let a=&spectrum[y*half..(y+1)*half];
                let (da,db)=dst.split_at_mut(s.w);
                let b=if db.is_empty(){None}else{Some(&spectrum[(y+1)*half..(y+2)*half])};
                let bin=|src:&[C],k:usize|{
                    if k.min(p.w-k)>=half{C::default()}
                    else if k==0||(p.w%2==0&&k==p.w/2){C::new(src[k].re,0.0)}
                    else if k<half{src[k]}else{src[p.w-k].conj()}
                };
                for (k,v) in row.iter_mut().enumerate(){
                    let a=bin(a,k);
                    let b=b.map_or(C::default(),|b|bin(b,k));
                    *v=C::new(a.re-b.im,a.im+b.re);
                }
                ri.process_with_scratch(row,scratch);
                for (v,z) in da.iter_mut().zip(&row[96..96+s.w]){*v=z.re/p.len() as f64;}
                for (v,z) in db.iter_mut().zip(&row[96..96+s.w]){*v=z.im/p.len() as f64;}
            });
    }
    out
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
