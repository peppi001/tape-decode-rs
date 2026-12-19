// Shared by the FP64 and FP32 engines. Compute phase in double precision
// before rounding each component to the working sample type.
fn phasor(amplitude:Real,cycles:f64,index:f64)->C {
    let v=num_complex::Complex64::from_polar(amplitude as f64,-std::f64::consts::TAU*cycles*index);
    C::new(v.re as Real,v.im as Real)
}
pub fn carrier(n:usize,cycles:f64)->Vec<C>{(0..n).map(|i|phasor(1.0,cycles,i as f64)).collect()}
// Both supported sample types are represented as independent Real lanes.
pub trait GaussianSample: Copy + Default + Send + Sync + Add<Output=Self> + Mul<Real,Output=Self> {
    const LANES: usize;
    fn lanes(a: &[Self]) -> &[Real];
    fn lanes_mut(a: &mut [Self]) -> &mut [Real];
    fn to_complex(self)->C;
    fn from_complex(v:C)->Self;
}
impl GaussianSample for Real {
    const LANES: usize=1;
    fn lanes(a:&[Self])->&[Real]{a}
    fn lanes_mut(a:&mut [Self])->&mut [Real]{a}
    fn to_complex(self)->C{C::new(self,0.0)}
    fn from_complex(v:C)->Self{v.re}
}
impl GaussianSample for C {
    const LANES: usize=2;
    fn to_complex(self)->C{self}
    fn from_complex(v:C)->Self{v}
    fn lanes(a:&[Self])->&[Real]{
        // Complex<Real> is repr(C), with two consecutive Real fields, re and im.
        // The returned slice borrows exactly the initialized input storage.
        unsafe {std::slice::from_raw_parts(a.as_ptr().cast::<Real>(),a.len()*2)}
    }
    fn lanes_mut(a:&mut [Self])->&mut [Real]{
        // The exclusive borrow covers both components of every complex sample.
        unsafe {std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<Real>(),a.len()*2)}
    }
}
// Frequency-domain evaluation of the same finite, normalized Gaussian FIR.
// The padded row contains all samples needed by the valid central outputs.
// Circular convolution cannot wrap into that central interval.
struct GaussianFftPlan{
    n:usize,
    forward:Arc<dyn Fft<Real>>,
    inverse:Arc<dyn Fft<Real>>,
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
fn gaussian_fft_plan(w:usize,sigma:Real,weights:&[Real])->Arc<GaussianFftPlan>{
    GAUSSIAN_PLANS.with(|cache|{
        let key=(w,sigma.to_bits() as u64);
        let mut cache=cache.borrow_mut();
        if let Some(plan)=cache.get(&key){return plan.clone()}
        let r=weights.len()/2;
        let n=smooth_fft_len(w+2*r);
        let mut planner=FftPlanner::<Real>::new();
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
        for v in &mut kernel{*v/=n as Real;}
        let plan=Arc::new(GaussianFftPlan{n,forward,inverse,kernel,scratch_len});
        // Only a handful of fixed filter widths/sigmas are used by the engine.
        // Keep the cache bounded even for internal tests with other geometries.
        if cache.len()>=32{cache.clear();}
        cache.insert(key,plan.clone());
        plan
    })
}
fn gaussian_fft<T:GaussianSample>(a:&[T],s:Shape,sigma:Real,b:Boundary,weights:&[Real])->Vec<T>{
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
    width:usize,n:usize,forward:Arc<dyn Fft<Real>>,inverse:Arc<dyn Fft<Real>>,
    kernels:[Vec<C>;B],weights:[Vec<Real>;B],carriers:[Vec<C>;B],scratch_len:usize,
    left_tail:[Vec<Real>;B],right_tail:[Vec<Real>;B],
}
pub(crate) struct MultiEnvelopeScratch{spectrum:Vec<C>,work:Vec<C>,fft:Vec<C>}
impl<const B:usize> MultiEnvelopePlan<B>{
    pub(crate) fn new(width:usize,bands:[(f64,Real);B])->Self{
        let weights=bands.map(|(_,sigma)|{
            let r=(4.0*sigma+0.5) as isize;
            let mut w:Vec<_>=(-r..=r).map(|j|(-0.5*(j as Real/sigma).powi(2)).exp()).collect();
            let sum:Real=w.iter().sum();for v in &mut w{*v/=sum;}w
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
                let phase=phasor(1.0,bands[b].0,j as f64);
                k[(-j).rem_euclid(n as isize) as usize]=phase*w;
            }
            forward.process_with_scratch(&mut k,&mut scratch);
            for v in &mut k{*v/=n as Real;}k
        });
        let carriers=bands.map(|(cycles,_)|carrier(width,cycles));
        let left_tail=std::array::from_fn(|b|{let r=weights[b].len()/2;(0..r).map(|x|weights[b][..r-x].iter().sum()).collect()});
        let right_tail=std::array::from_fn(|b|{let r=weights[b].len()/2;(0..r).map(|x|weights[b][r+x+1..].iter().sum()).collect()});
        Self{width,n,forward,inverse,kernels,weights,carriers,scratch_len,left_tail,right_tail}
    }
    pub(crate) fn scratch(&self)->MultiEnvelopeScratch{
        MultiEnvelopeScratch{spectrum:vec![C::default();self.n],work:vec![C::default();self.n],fft:vec![C::default();self.scratch_len]}
    }
    pub(crate) fn forward_row(&self,row:&[Real],s:&mut MultiEnvelopeScratch){
        assert_eq!(row.len(),self.width);
        for (z,&v) in s.spectrum[..self.width].iter_mut().zip(row){*z=C::new(v,0.0);}
        s.spectrum[self.width..].fill(C::default());
        self.forward.process_with_scratch(&mut s.spectrum,&mut s.fft);
    }
    // Nearest extension of the *modulated* input. Zero-padded FFT gives
    // the in-range contribution; missing taps multiply the constant
    // complex endpoint. Precomputed sums avoid a direct FIR at edges.
    // Return the unscaled Gaussian result, as ComplexRowFilter::apply.
    pub(crate) fn nearest_band(&self,band:usize,row:&[Real],dst:&mut[C],x0:usize,x1:usize,s:&mut MultiEnvelopeScratch){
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
    forward:Arc<dyn Fft<Real>>,inverse:Arc<dyn Fft<Real>>,
    kernels:[Vec<C>;2],carriers:[Vec<C>;2],
    extension:Vec<usize>,low_weights:Vec<Real>,
    edge_points:Vec<(usize,Vec<usize>)>,
    edge_terms:[Vec<(usize,Vec<(usize,C)>)>;2],
    scratch_len:usize,
}
pub(crate) struct CombinedTemporalScratch{
    spectrum:Vec<C>,work:Vec<C>,fft:Vec<C>,edge_hp:Vec<Real>,
}
impl CombinedTemporalPlan{
    pub(crate) fn new(width:usize,x0:usize,x1:usize,bands:[(f64,Real);2])->Self{
        assert!(width>0&&x0<=x1&&x1<=width);
        let gaussian_weights=|sigma:Real|{
            let r=(4.0*sigma+0.5) as isize;
            let mut w:Vec<_>=(-r..=r).map(|j|(-0.5*(j as Real/sigma).powi(2)).exp()).collect();
            let sum:Real=w.iter().sum();for v in &mut w{*v/=sum;}w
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
                k[(-j).rem_euclid(n as isize) as usize]=phasor(w,bands[b].0,j as f64);
            }
            forward.process_with_scratch(&mut k,&mut scratch);
            for (v,&l) in k.iter_mut().zip(&low){*v=*v*(C::new(1.0,0.0)-l)/n as Real;}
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
                    let unreflected=phasor(1.0,bands[b].0,j as f64);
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
    pub(crate) fn apply(&self,row:&[Real],a:&mut[C],b:&mut[C],s:&mut CombinedTemporalScratch){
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
    width:usize,radius:usize,weights:Vec<Real>,offsets:Vec<usize>,
    left:Vec<usize>,right:Vec<usize>,plan:Option<Arc<GaussianFftPlan>>,
}
pub(crate) struct ComplexRowScratch {buf:Vec<C>,fft:Vec<C>}
impl ComplexRowFilter {
    pub(crate) fn new(width:usize,sigma:Real,b:Boundary)->Self{
        Self::new_impl(width,sigma,b,false)
    }
    pub(crate) fn new_fft(width:usize,sigma:Real,b:Boundary)->Self{
        Self::new_impl(width,sigma,b,true)
    }
    fn new_impl(width:usize,sigma:Real,b:Boundary,force_fft:bool)->Self{
        assert!(width>0&&sigma>0.0);
        let radius=(4.0*sigma+0.5) as isize;
        let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as Real/sigma).powi(2)).exp()).collect();
        let sum:Real=weights.iter().sum();for v in &mut weights{*v/=sum;}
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
// V3 vertical Gaussian, sigma 1.0. Preserve gaussian() tap order.
pub(super) fn vertical_nearest_one(a:&[C],s:Shape,dst:Vec<C>)->Vec<C>{
    static WEIGHTS:std::sync::OnceLock<Vec<Real>>=std::sync::OnceLock::new();
    let weights=WEIGHTS.get_or_init(||{
        let mut w:Vec<Real>=(-4..=4).map(|j|(-0.5*(j as Real).powi(2)).exp()).collect();
        let sum:Real=w.iter().sum();
        for v in &mut w{*v/=sum;}
        w
    });
    fir_into(a,s,Boundary::Nearest,true,weights,dst)
}
pub fn gaussian<T:GaussianSample>(a:&[T],s:Shape,sigma:Real,vertical:bool,b:Boundary)->Vec<T>{
    assert_eq!(a.len(),s.len());
    if sigma<=0.0 || s.len()==0 {return a.to_vec()}
    let radius=(4.0*sigma+0.5) as isize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as Real/sigma).powi(2)).exp()).collect();
    let sum:Real=weights.iter().sum();for v in &mut weights{*v/=sum;}
    if !vertical && sigma>=8.0 && s.w>=128 && FFT_GAUSSIAN.with(Cell::get){
        return gaussian_fft(a,s,sigma,b,&weights);
    }
    fir_into(a,s,b,vertical,&weights,Vec::new())
}
// Reuse a full field when both passes overwrite every destination sample.
pub(super) fn real_fir_into(a:&[Real],s:Shape,sigma:Real,vertical:bool,dst:Vec<Real>)->Vec<Real>{
    assert_eq!(a.len(),s.len());
    assert!(sigma>0.0 && sigma<8.0);
    let radius=(4.0*sigma+0.5) as isize;
    let mut weights:Vec<_>=(-radius..=radius).map(|j|(-0.5*(j as Real/sigma).powi(2)).exp()).collect();
    let sum:Real=weights.iter().sum();for v in &mut weights{*v/=sum;}
    fir_into(a,s,Boundary::Reflect,vertical,&weights,dst)
}
fn fir_into<T:GaussianSample>(a:&[T],s:Shape,b:Boundary,vertical:bool,weights:&[Real],mut out:Vec<T>)->Vec<T>{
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
pub fn blur<T:GaussianSample>(a:&[T],s:Shape,sy:Real,sx:Real,b:Boundary)->Vec<T>{
    gaussian(&gaussian(a,s,sy,true,b),s,sx,false,b)
}
// Exact separable Gaussian of absolute luma/chroma differences, followed
// by the PAL temporal similarity. Keep only the vertical tap halo and
// the horizontal context of the active interval. The PAL geometry has
// sufficient real samples on both sides, so horizontal reflection never
// enters the requested output interval.
pub(crate) fn pal_similarity_rows(
    a:&[Real],b:&[Real],c:&[Real],d:&[Real],ga:&[Real],gb:&[Real],
    s:Shape,top:usize,bottom:usize,x0:usize,x1:usize,scale:Real
)->Vec<Real>{
    assert!([a,b,c,d,ga,gb].iter().all(|v|v.len()==s.len()));
    assert!(top<=bottom&&bottom<=s.h&&x0<x1&&x0>=20&&x1+20<=s.w);
    let weights=|sigma:Real|{
        let r=(4.0*sigma+0.5) as isize;
        let mut v:Vec<_>=(-r..=r).map(|j|(-0.5*(j as Real/sigma).powi(2)).exp()).collect();
        let sum:Real=v.iter().sum();for w in &mut v{*w/=sum;}v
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
pub fn smooth(v:Real)->Real {let v=v.clamp(0.0,1.0); v*v*(3.0-2.0*v)}
pub fn u16_round(v:Real)->u16 {v.clamp(0.0,65535.0).round_ties_even() as u16}
#[derive(Default)]
pub(super) struct NotchBuffers { spectrum:Vec<C>,columns:Vec<C>,pub(super) output:Vec<Real> }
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
pub(super) fn notch_reuse(a:&[Real],s:Shape,fs:f64,detail:Option<&crate::crosshatch::PalBand>,prune:bool,buf:&mut NotchBuffers)->Vec<Real>{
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
            for (y,v) in col.iter_mut().enumerate(){*v*=mask[y*p.w+x] as Real;}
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
                for (v,z) in da.iter_mut().zip(&row[96..96+s.w]){*v=z.re/p.len() as Real;}
                for (v,z) in db.iter_mut().zip(&row[96..96+s.w]){*v=z.im/p.len() as Real;}
            });
    }
    out
}
