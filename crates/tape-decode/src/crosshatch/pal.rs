// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! PAL unified crosshatch correction with one final quantization.
use super::{valid_row,FieldMeta,Geometry};
use crate::crosshatch::dsp::*;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::time::Instant;
#[inline]
fn magnitude(v:C)->f64{v.norm_sqr().sqrt()}
const FS:f64=17.734375;
const R:Boundary=Boundary::Reflect;
const N:Boundary=Boundary::Nearest;
const SOS:[[[f64;5];3];3]=[
[[0.0015101182233910517,0.0030202364467821034,0.0015101182233910517,-1.6181231205051385,0.7783429385944722],[1.0,0.0,-1.0,-1.5856523720801845,0.8590084523609527],[1.0,-2.0,1.0,-1.8054364315324796,0.9096105782122478]],
[[0.0015101182233910493,0.0030202364467820987,0.0015101182233910493,-1.1299622185723825,0.7783429385944725],[1.0,0.0,-1.0,-1.0207312784051608,0.8743533759820661],[1.0,-2.0,1.0,-1.3473222889339775,0.8936468898100084]],
[[0.0015101182233910498,0.0030202364467820995,0.0015101182233910498,-0.4224039442568371,0.7783429385944722],[1.0,0.0,-1.0,-0.24507628040610568,0.8810785970499448],[1.0,-2.0,1.0,-0.6401525800059648,0.8868257357033061]]];
const ZI:[[[f64;2];3];3]=[
[[0.036191041131291415,-0.02783431293715098],[-0.03770115935468247,-0.037701159354682455],[0.0,0.0]],
[[0.007806125623832542,-0.005741114389319634],[-0.009316243847223592,-0.009316243847223592],[0.0,0.0]],
[[0.002944708224398306,-0.0019572644849096916],[-0.004454826447789355,-0.004454826447789357],[0.0,0.0]]];
fn sos_row(row:&[f64],h:usize,v:&mut Vec<f64>){
    let edge=21;
    v.clear();
    for j in (1..=edge).rev(){v.push(2.0*row[0]-row[j]);}
    v.extend_from_slice(row);
    for j in 1..=edge{v.push(2.0*row[row.len()-1]-row[row.len()-1-j]);}
    for _ in 0..2 {
        let start=v[0];let mut z=ZI[h];for a in &mut z{a[0]*=start;a[1]*=start;}
        for a in v.iter_mut(){
            for (p,state) in SOS[h].iter().zip(&mut z){
                let y=p[0]**a+state[0];state[0]=p[1]**a-p[3]*y+state[1];state[1]=p[2]**a-p[4]*y;*a=y;
            }
        }
        v.reverse();
    }
}
// PAL geometry is fixed by Corrector::new. Cache the spatial taper,
// preserving vertical-then-horizontal FIR arithmetic.
fn spatial_taper(g:&Geometry)->&'static [f64]{
    static TAPER:std::sync::OnceLock<Vec<f64>>=std::sync::OnceLock::new();
    TAPER.get_or_init(||field_worker(||{
        let s=g.shape();
        let mask:Vec<f64>=(0..s.len()).map(|i|if (22..285).contains(&(i/s.w))&&(g.x0..g.x1).contains(&(i%s.w)){1.0}else{0.0}).collect();
        blur(&mask,s,1.2,3.0,N)
    })).as_slice()
}
fn phase_rows(ch:&[f64],m:&FieldMeta,g:&Geometry,threshold:f64)->Vec<bool>{
    let s=g.shape();
    let (top,bottom)=g.bounds();
    let mut needed=vec![false;s.h];
    for r in top..bottom{
        if !valid_row(m,r){continue}
        if !ch[r*s.w+g.x0+1..r*s.w+g.x1].iter().any(|&v|v>threshold){continue}
        for delta in -6isize..=6{
            let y=index(r as isize+delta,s.h,R);
            needed[y]=true;
            needed[(y+2)%s.h]=true;
            needed[(y+s.h-2)%s.h]=true;
        }
    }
    needed
}
fn masked_envelope(mut out:Vec<C>,input:&[u16],s:Shape,cycles:f64,sigma:f64,needed:&[bool])->Vec<C>{
    let carr=carrier(s.w,cycles);
    let filter=ComplexRowFilter::new(s.w,sigma,R);
    out.resize(s.len(),C::default());
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate()
        .for_each_init(||(vec![C::default();s.w],filter.scratch()),|(row,scratch),(r,dst)|{
            if !needed[r]{dst.fill(C::default());return}
            for ((v,&a),&c) in row.iter_mut().zip(&input[r*s.w..(r+1)*s.w]).zip(&carr){*v=c*(a as f64);}
            filter.apply(row,dst,scratch);
            for v in dst{*v=*v*2.0;}
        });
    out
}
// Compute the original geometric gate once per column and validity once
// per row. The multiplication order is identical to the scalar reference.
fn weights_rows(mut out:Vec<f64>,ch:&[f64],amp:&[f64],m:&FieldMeta,g:&Geometry,ct:f64,cs:f64,at:f64,as_:f64)->Vec<f64>{
    let s=g.shape();
    let (top,bottom)=g.bounds();
    let taper:Vec<f64>=(g.x0..g.x1).map(|x|
        ((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0)
    ).collect();
    out.resize(s.len(),0.0);out.fill(0.0);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate()
        .skip(top).take(bottom-top).for_each(|(r,dst)|{
            if !valid_row(m,r){return}
            let start=r*s.w+g.x0;
            let end=r*s.w+g.x1;
            for (((v,&c),&a),&t) in dst[g.x0..g.x1].iter_mut().zip(&ch[start..end]).zip(&amp[start..end]).zip(&taper){
                *v=t*((c-ct)/cs).clamp(0.0,1.0)*((a-at)/as_).clamp(0.0,1.0);
            }
        });
    out
}
// Generate the line-mode amplitude and normalized phase together.
// The same magnitude feeds the Gaussian amplitude estimate and the
// phase denominator; no reciprocal multiplication or FMA is introduced.
fn phase_and_unit(mut amp:Vec<f64>,mut unit:Vec<C>,a:&[C],s:Shape)->(Vec<f64>,Vec<C>){
    amp.resize(s.len(),0.0);unit.resize(s.len(),C::default());
    amp.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).zip(unit.par_chunks_mut(s.w)).enumerate().for_each(|(r,(dst,phase))|{
        let center=&a[r*s.w..(r+1)*s.w];
        let f=(r+2)%s.h;let b=(r+s.h-2)%s.h;
        let forward=&a[f*s.w..(f+1)*s.w];
        let back=&a[b*s.w..(b+1)*s.w];
        for ((((v,u),&q),&f),&b) in dst.iter_mut().zip(phase).zip(center).zip(forward).zip(back){
            let q=(q*2.0-f-b)*0.25;
            *v=magnitude(q);
            *u=q/(*v+1e-6);
        }
    });
    (amp,unit)
}
fn gradient_rows(mut out:Vec<f64>,lo:&[f64],s:Shape)->Vec<f64>{
    out.resize(s.len(),0.0);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate().for_each(|(r,dst)|{
        let t=r.saturating_sub(1);let b=(r+1).min(s.h-1);
        let row=&lo[r*s.w..(r+1)*s.w];
        let top=&lo[t*s.w..(t+1)*s.w];
        let bottom=&lo[b*s.w..(b+1)*s.w];
        let dy=(b-t) as f64;
        for (x,v) in dst.iter_mut().enumerate(){
            let l=x.saturating_sub(1);let h=(x+1).min(s.w-1);
            *v=((row[h]-row[l])/(h-l) as f64).abs()+0.55*((bottom[x]-top[x])/dy).abs();
        }
    });
    out
}
#[cfg_attr(test,derive(Clone))]
pub struct Prepared {
    z:Vec<u16>, spatial:Vec<f64>, temporal:Temporal,
    pub(crate) stage_seconds:[f64;5],
}
#[cfg_attr(test,derive(Clone))]
#[derive(Default)]
struct Temporal {lo:Vec<f64>,ch:Vec<f64>,g:Vec<f64>,valid:Vec<f64>,edge:Vec<f64>,es:[Vec<C>;2]}

fn unified_spatial(mut out:Vec<f64>,phase_gate:&[f64],base:&[f64],ch:&[f64],unit:&[C],m:&FieldMeta,g:&Geometry)->Vec<f64>{
    let s=g.shape();

    let taper=spatial_taper(g);
    let fixed=[(0.627,19.0,0.35,300.0),(1.26,13.0,0.87,300.0),(2.51,9.0,0.97,220.0)];
    let adaptive=[(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)];
    let fc=fixed.map(|(f,_,_,_)|carrier(s.w,f/FS));
    let ac=adaptive.map(|(h,_,_)|carrier(s.w,h as f64*1.254/FS));
    let multi=MultiEnvelopePlan::<3>::new(s.w,fixed.map(|(f,sigma,_,_)|(f/FS,sigma)));
    let af=adaptive.map(|(_,sigma,_)|ComplexRowFilter::new(s.w,sigma,R));
    let (top,bottom)=g.bounds();
    out.resize(base.len(),0.0);out.copy_from_slice(base);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate().skip(top).take(bottom-top)
        .for_each_init(||{
            let as_:[ComplexRowScratch;3]=std::array::from_fn(|i|af[i].scratch());
            (vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],
             vec![0.0;s.w],vec![0.0;s.w],vec![0.0;s.w],vec![0.0;s.w],Vec::with_capacity(s.w+42),as_,multi.scratch())
        },|(modulated,e,refs,pred,corr,budget,confidence,sos_buf,as_,multi_s),(r,dst)|{
            if !valid_row(m,r){return}
            let start=r*s.w;
            let input=&base[start..start+s.w];
            let u=&unit[start..start+s.w];
            let pg=&phase_gate[start..start+s.w];
            let fixed_active=(22..285).contains(&r);
            for x in g.x0..g.x1{
                confidence[x]=if fixed_active{
                    let geo=((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0);
                    0.85*geo*taper[start+x]*smooth((ch[start+x]-1500.0)/5500.0)
                }else{0.0};
            }
            let fixed_needed=confidence[g.x0..g.x1].iter().any(|&v|v>0.0);
            let phase_needed=pg[g.x0..g.x1].iter().any(|&v|v>0.0);
            if !fixed_needed&&!phase_needed{return}
            corr.fill(0.0);
            if fixed_needed{multi.forward_row(input,multi_s);}
            // 0.627 MHz has only the fixed estimate. 1.26/2.51 MHz
            // also have a phase-tracked estimate; use complementary gains.
            for lane in 0..3{
                budget.fill(0.0);
                if fixed_needed{
                    let (_,_,k,th)=fixed[lane];
                    multi.nearest_band(lane,input,e,g.x0,g.x1,multi_s);
                    for x in g.x0..g.x1{
                        let q=e[x]*2.0;
                        let w=confidence[x]*((magnitude(q)-th)/(th*2.0)).clamp(0.0,1.0)*k;
                        budget[x]=w;
                        corr[x]+=w*(q*fc[lane][x].conj()).re;
                    }
                }
                if lane==0||!phase_needed{continue}
                let h=lane-1;
                let (order,_,k)=adaptive[h];
                for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(modulated.iter_mut()).zip(u).zip(&ac[h]).zip(input){
                    *reference=phase.conj()*u.powu(order as u32);
                    *d=reference.conj()*a;
                }
                af[h].apply(modulated,e,&mut as_[h]);
                for ((v,&a),&b) in pred.iter_mut().zip(e.iter()).zip(refs.iter()){*v=(a*b).re*2.0;}
                sos_row(pred,h,sos_buf);
                for x in g.x0..g.x1{corr[x]+=(1.0-budget[x])*k*pg[x]*sos_buf[21+x];}
            }
            // Third phase-tracked harmonic has no overlapping fixed
            // estimate. Apply its phase-tracked filter and gain.
            if phase_needed{
                let h=2;let (order,_,k)=adaptive[h];
                for ((((reference,d),&u),&phase),&a) in refs.iter_mut().zip(modulated.iter_mut()).zip(u).zip(&ac[h]).zip(input){
                    *reference=phase.conj()*u.powu(order as u32);*d=reference.conj()*a;
                }
                af[h].apply(modulated,e,&mut as_[h]);
                for ((v,&a),&b) in pred.iter_mut().zip(e.iter()).zip(refs.iter()){*v=(a*b).re*2.0;}
                sos_row(pred,h,sos_buf);
                for x in g.x0..g.x1{corr[x]+=k*pg[x]*sos_buf[21+x];}
            }
            for x in g.x0..g.x1{dst[x]=input[x]-corr[x];}
        });
    out
}
// Finite Gaussian filtering with reflected boundaries.
 // Pack two real amplitude rows to avoid a separate complex transform
 // for each real row; the vertical FIR retains its original tap order.
fn analysis_blur_packed(mut out:Vec<f64>,tmp:&mut Vec<f64>,a:&[f64],s:Shape,sy:f64,sx:f64)->Vec<f64>{
    *tmp=real_fir_into(a,s,sy,true,std::mem::take(tmp));
    let a=&*tmp;
    let filter=ComplexRowFilter::new_fft(s.w,sx,R);
    out.resize(s.len(),0.0);
    out.par_chunks_mut(2*s.w).with_min_len(parallel_min_len().max(4)).zip(a.par_chunks(2*s.w))
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],filter.scratch()),|(input,output,scratch),(dst,src)|{
            let (a,b)=src.split_at(s.w);
            for (x,v) in input.iter_mut().enumerate(){*v=C::new(a[x],b.get(x).copied().unwrap_or(0.0));}
            filter.apply(input,output,scratch);
            let (a,b)=dst.split_at_mut(s.w);
            for (v,z) in a.iter_mut().zip(output.iter()){*v=z.re;}
            for (v,z) in b.iter_mut().zip(output.iter()){*v=z.im;}
        });
    out
}
fn combined_temporal_envelopes([mut a,mut b]:[Vec<C>;2],input:&[f64],s:Shape,top:usize,bottom:usize,x0:usize,x1:usize)->(Vec<C>,Vec<C>){
    let plan=CombinedTemporalPlan::new(s.w,x0,x1,[(1.881/FS,9.0),(3.135/FS,8.0)]);
    a.resize(s.len(),C::default());b.resize(s.len(),C::default());
    a.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).zip(b.par_chunks_mut(s.w)).zip(input.par_chunks(s.w)).enumerate()
        .for_each_init(||plan.scratch(),|scratch,(r,((a,b),row))|{
            if r>=top&&r<bottom{
                for dst in [&mut *a,&mut *b]{dst[..x0].fill(C::default());dst[x1..].fill(C::default());}
                plan.apply(row,a,b,scratch);
            }else{a.fill(C::default());b.fill(C::default());}
        });
    (a,b)
}
// Fuse chroma modulation, horizontal filtering and magnitude in a
// row-local loop; avoid a full-field complex chroma intermediate.
fn chroma_magnitude_rows(mut out:Vec<f64>,c:&[u16],s:Shape)->Vec<f64>{
    let carr=carrier(s.w,0.25);
    let filter=ComplexRowFilter::new_fft(s.w,6.0,R);
    out.resize(s.len(),0.0);
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).zip(c.par_chunks(s.w))
        .for_each_init(||(vec![C::default();s.w],vec![C::default();s.w],filter.scratch()),
            |(row,e,scratch),(dst,src)|{
                for ((v,&a),&c) in row.iter_mut().zip(src).zip(&carr){*v=c*(a as f64);}
                filter.apply(row,e,scratch);
                for (v,&q) in dst.iter_mut().zip(e.iter()){*v=magnitude(q*2.0);}
            });
    out
}
// Both phase-dependent gates are zero unless chroma exceeds 3500.
// Preserve every full phase row used by adaptive filtering, all rows
// contributing to the amplitude Gaussian (radius 6), and the +/-2
// line-mode neighbors. Chroma, fixed harmonics and temporal neighbor
// envelopes are never omitted on the basis of the current gate.
fn sparse_analysis(work:&mut Workspace,ch:Vec<f64>,y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry)->(Vec<f64>,Vec<f64>,Vec<C>){
    let s=g.shape();
    work.raw=chroma_magnitude_rows(std::mem::take(&mut work.raw),c,s);
    let ch=analysis_blur_packed(ch,&mut work.tmp,&work.raw,s,1.2,5.0);
    let needed=phase_rows(&ch,m,g,3500.0);
    if !needed.iter().any(|&v|v){
        return (ch,vec![0.0;s.len()],vec![C::default();s.len()]);
    }
    let e=masked_envelope(std::mem::take(&mut work.envelope),y,s,1.254/FS,9.0,&needed);
    let (raw_amp,unit)=phase_and_unit(std::mem::take(&mut work.raw),std::mem::take(&mut work.unit),&e,s);
    work.envelope=e;
    let amp=analysis_blur_packed(std::mem::take(&mut work.amp),&mut work.tmp,&raw_amp,s,1.4,6.0);
    work.raw=raw_amp;
    (ch,amp,unit)
}
/// Independent, chroma-gated notches in ascending harmonic order.
/// Keep intermediate luma in f64; quantize once after all enabled bands.
/// The factory single-notch path retains the exact original arithmetic.
pub(super) fn correct_detail(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,settings:&crate::crosshatch::PalSettings)->(Vec<u16>,[f64;3]){
    if !settings.bands.iter().any(|b|b.enabled&&b.strength>0.0){return (y.to_vec(),[0.0;3])}
    let s=g.shape();
    let began=Instant::now();
    let ch=analysis_blur_packed(Vec::new(),&mut Vec::new(),&chroma_magnitude_rows(Vec::new(),c,s),s,1.2,5.0);
    let analysis=began.elapsed().as_secs_f64();
    let crop=Shape{h:286,w:g.x1-g.x0};
    let mut a=Vec::with_capacity(crop.len());
    for r in 24..310{a.extend(y[r*s.w+g.x0..r*s.w+g.x1].iter().map(|&v|v as f64));}
    let mut notch=0.0;
    let mut correction=0.0;
    for band in settings.bands.iter().filter(|b|b.enabled&&b.strength>0.0){
        let began=Instant::now();
        // Filter the remaining luma, not six copies of the original:
        // overlapping bands must not subtract the same signal repeatedly.
        let residual=pal_detail_notch(&a,crop,FS,band);
        notch+=began.elapsed().as_secs_f64();
        let began=Instant::now();
        for yy in 0..crop.h{
            let r=yy+24;
            if !valid_row(m,r){continue}
            for x in 0..crop.w{
                let i=yy*crop.w+x;
                let dst=r*s.w+g.x0+x;
                let fade=(yy.min(crop.h-1-yy) as f64/6.0).min(1.0)*(x.min(crop.w-1-x) as f64/12.0).min(1.0);
                let gate=smooth((ch[dst]-band.chroma_threshold)/band.chroma_ramp)*fade;
                a[i]-=gate*residual[i];
            }
        }
        correction+=began.elapsed().as_secs_f64();
    }
    let began=Instant::now();
    let mut out=y.to_vec();
    for yy in 0..crop.h{
        let r=yy+24;
        if !valid_row(m,r){continue}
        for x in 0..crop.w{out[r*s.w+g.x0+x]=u16_round(a[yy*crop.w+x]);}
    }
    (out,[analysis,notch,correction+began.elapsed().as_secs_f64()])
}
// Scratch belongs to a single stream. Only retired history may be recycled.
#[derive(Default)]
pub(super) struct Workspace {
    notch:NotchBuffers,
    raw:Vec<f64>,tmp:Vec<f64>,amp:Vec<f64>,base:Vec<f64>,gate:Vec<f64>,
    unit:Vec<C>,envelope:Vec<C>,crop:Vec<f64>,pub(super) retired:Option<Prepared>,
}
pub(super) fn prepare(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry)->Prepared{
    prepare_with_strength(y,c,m,g,1.0,1.0,false)
}
pub(super) fn prepare_with_strength(y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,notch_strength:f64,spatial_strength:f64,protect_edges:bool)->Prepared{
    prepare_reusing(&mut Workspace::default(),y,c,m,g,notch_strength,spatial_strength,protect_edges)
}
pub(super) fn prepare_reusing(work:&mut Workspace,y:&[u16],c:&[u16],m:&FieldMeta,g:&Geometry,notch_strength:f64,spatial_strength:f64,protect_edges:bool)->Prepared{
    use std::mem::take;
    let (mut z,spare,old)=work.retired.take().map(|p|(p.z,p.spatial,p.temporal)).unwrap_or_default();
    let s=g.shape();
    let began=Instant::now();
    // One chroma confidence estimate for notch, spatial and temporal gates.
    let (ch,amp,unit)=sparse_analysis(work,old.ch,y,c,m,g);
    let analysis_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    let crop=Shape{h:286,w:g.x1-g.x0};
    let a=&mut work.crop;a.clear();
    for r in 24..310{a.extend(y[r*s.w+g.x0..r*s.w+g.x1].iter().map(|&v|v as f64));}
    let q=notch_reuse(a,crop,FS,None,true,&mut work.notch);
    let base=&mut work.base;base.clear();base.extend(y.iter().map(|&v|v as f64));
    let (top,bottom)=g.bounds();
    for yy in 0..crop.h{
        let r=yy+24;
        if r<top||r>=bottom||!valid_row(m,r){continue}
        for x in 0..crop.w{
            let i=yy*crop.w+x;let dst=r*s.w+g.x0+x;
            let fade=(yy.min(crop.h-1-yy) as f64/6.0).min(1.0)*(x.min(crop.w-1-x) as f64/12.0).min(1.0);
            base[dst]=a[i]-q[i]*smooth((ch[dst]-1000.0)/3000.0)*fade*notch_strength;
        }
    }
    work.notch.output=q;
    let notch_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    work.gate=weights_rows(take(&mut work.gate),&ch,&amp,m,g,3500.0,8500.0,850.0,2300.0);
    let mut spatial=unified_spatial(spare,&work.gate,base,&ch,&unit,m,g);
    let spatial_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    if protect_edges && spatial_strength!=0.0 {
        super::detail::protect_spatial_edges(&base,&mut spatial,m,g);
    }
    if spatial_strength!=1.0 { for (v,&b) in spatial.iter_mut().zip(base.iter()) {*v=b+(*v-b)*spatial_strength;} }
    work.unit=unit;
    let detail_seconds=began.elapsed().as_secs_f64();
    let began=Instant::now();
    work.tmp=real_fir_into(&spatial,s,0.65,true,take(&mut work.tmp));
    let lo=real_fir_into(&work.tmp,s,5.0,false,old.lo);
    let weight=weights_rows(old.g,&ch,&amp,m,g,4200.0,7000.0,1000.0,2200.0);
    work.amp=amp;
    let valid=(0..s.h).map(|r|if valid_row(m,r){1.0}else{0.0}).collect();
    let mut edge=old.edge;
    if weight.iter().all(|&v|v==0.0){edge.resize(s.len(),1.0);edge.fill(1.0);}else{
        work.raw=gradient_rows(take(&mut work.raw),&lo,s);
        work.tmp=real_fir_into(&work.raw,s,1.0,true,take(&mut work.tmp));
        edge=real_fir_into(&work.tmp,s,3.0,false,edge);
        edge.par_iter_mut().with_min_len(parallel_min_len().max(4096)).for_each(|v|*v=1.0/(1.0+(*v/1900.0).powi(2)));
    }
    // These are estimates of the remaining temporal harmonics on the
    // unquantized spatial signal. Keep all neighboring active rows.
    let (a,b)=combined_temporal_envelopes(old.es,&spatial,s,top,bottom,g.x0,g.x1);
    let temporal_seconds=began.elapsed().as_secs_f64();
    z.clear();z.extend_from_slice(y);
    Prepared{z,spatial,temporal:Temporal{lo,ch,g:weight,valid,edge,es:[a,b]},
        stage_seconds:[notch_seconds,analysis_seconds,spatial_seconds,detail_seconds,temporal_seconds]}
}
pub(super) fn pair_similarity(p:&Prepared,n:&Prepared,d:usize,g:&Geometry)->Vec<f64>{
    let t=&p.temporal;
    let n=&n.temporal;
    let s=g.shape();
    let (top,bottom)=g.bounds();
    let scale=if d==2{1450.0}else{1150.0};
    pal_similarity_rows(&t.lo,&n.lo,&t.ch,&n.ch,&t.g,&n.g,s,top,bottom,g.x0,g.x1,scale)
}
// Use the symmetric similarity once per pair. Apply the neighbor mask and
// distance in the original order, and accumulate in chronological order.
// No directional weight image needs to be allocated.
pub(super) fn finish_cached(p:&Prepared,neighbors:&[(&Prepared,usize,&[f64])],g:&Geometry)->Vec<u16>{
    finish_cached_with_strength(p,neighbors,g,1.0)
}
pub(super) fn finish_cached_with_strength(p:&Prepared,neighbors:&[(&Prepared,usize,&[f64])],g:&Geometry,temporal_strength:f64)->Vec<u16>{
    let t=&p.temporal;
    let s=g.shape();
    assert!(neighbors.len()<=4);
    let neighbors:Vec<_>=neighbors.iter().map(|(p,d,w)|(
        &p.temporal,
        if *d==2{1.0}else{0.65},*w
    )).collect();
    let refs=[carrier(s.w,1.881/FS),carrier(s.w,3.135/FS)];
    let mut out=p.z.clone();
    out.par_chunks_mut(s.w).with_min_len(parallel_min_len().max(4)).enumerate().for_each(|(r,row)|{
        for (x,v) in row.iter_mut().enumerate(){
            let i=r*s.w+x;
            // The fused pair estimator deliberately omits rows and samples
            // outside both gates. A zero current gate implies exact identity.
            if t.g[i]==0.0{*v=u16_round(p.spatial[i]);continue}
            let mut weights=[0.0;4];
            let mut sum=0.8;
            for (k,(n,d,w)) in neighbors.iter().enumerate(){
                weights[k]=w[i]*n.valid[r]*d;
                sum+=weights[k];
            }
            let mut corr=0.0;
            for b in 0..2{
                let e=t.es[b][i];let mut num=e*0.8;
                for (k,(n,_,_)) in neighbors.iter().enumerate(){num+=n.es[b][i]*weights[k];}
                corr+=[0.83,0.95][b]*t.g[i]*t.edge[i]*((e-num/sum)*refs[b][x].conj()).re;
            }
            *v=u16_round(p.spatial[i]-corr*temporal_strength);
        }
    });
    out
}


pub(super) fn finish(p:&Prepared,neighbors:&[(&Prepared,usize)],g:&Geometry)->Vec<u16>{
    finish_with_strength(p,neighbors,g,1.0)
}
pub(super) fn finish_with_strength(p:&Prepared,neighbors:&[(&Prepared,usize)],g:&Geometry,temporal_strength:f64)->Vec<u16>{
    let weights:Vec<_>=neighbors.iter().map(|(n,d)|pair_similarity(p,n,*d,g)).collect();
    let cached:Vec<_>=neighbors.iter().zip(&weights).map(|(&(n,d),w)|(n,d,w.as_slice())).collect();
    finish_cached_with_strength(p,&cached,g,temporal_strength)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn custom_motor_crosshatch_extreme_protected_samples_and_cached_finish(){
        let g=Geometry{system:crate::crosshatch::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let s=g.shape();
        let y:Vec<u16>=(0..s.len()).map(|i|(30000.0+3500.0*(i as f64*0.45).cos()+(i*71%300) as f64).round() as u16).collect();
        let c:Vec<u16>=(0..s.len()).map(|i|[42767,32767,22767,32767][(i%s.w)%4]).collect();
        let mut m=FieldMeta::default();m.dropouts.field_line.push(120);
        with_fft_gaussian(true,||{
            let p=prepare(&y,&c,&m,&g);
            assert!(p.spatial.iter().all(|v|v.is_finite()));
            let sim=pair_similarity(&p,&p,2,&g);
            let a=finish(&p,&[(&p,2)],&g);
            let b=finish_cached(&p,&[(&p,2,&sim)],&g);
            assert_eq!(a,b);
            for i in 0..s.len(){if crate::crosshatch::gate(&g,&m,i)==0.0{assert_eq!(a[i],y[i]);}}
            assert!(a.iter().zip(&y).any(|(a,b)|a!=b));
            let bypass=prepare_with_strength(&y,&c,&m,&g,0.0,0.0,false);
            assert_eq!(finish_with_strength(&bypass,&[(&bypass,2)],&g,0.0),y);
            let detail=prepare_with_strength(&y,&c,&m,&g,1.0,1.0,true);
            let corrected=finish(&detail,&[(&detail,2)],&g);
            for i in 0..s.len(){if crate::crosshatch::gate(&g,&m,i)==0.0{assert_eq!(corrected[i],y[i]);}}
            let bypass_detail=prepare_with_strength(&y,&c,&m,&g,0.0,0.0,true);
            assert_eq!(finish_with_strength(&bypass_detail,&[(&bypass_detail,2)],&g,0.0),y);
        });
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;
    fn geometry()->Geometry {
        Geometry{system:crate::crosshatch::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107}
    }
    fn scene(g:&Geometry,seq:usize)->(Vec<u16>,Vec<u16>,FieldMeta){
        let y=(0..g.samples()).map(|i|(30000.0+3500.0*(i as f64*0.45+seq as f64).cos()+(i*71%300) as f64).round() as u16).collect();
        let c=(0..g.samples()).map(|i|if seq==1 || (seq==2 && i/g.width<140){32767}else{[42767,32767,22767,32767][(i%g.width)%4]}).collect();
        let mut m=FieldMeta::default();
        if seq==2{m.dropouts.field_line.push(210);}
        (y,c,m)
    }
    #[test]
    fn retired_buffers_match_fresh_fields(){
        let g=geometry();
        let mut w=Workspace::default();
        with_fft_gaussian(true,||{
            for seq in 0..4 {
                let (y,c,m)=scene(&g,seq);
                let a=prepare_with_strength(&y,&c,&m,&g,1.0,1.0,true);
                let b=prepare_reusing(&mut w,&y,&c,&m,&g,1.0,1.0,true);
                assert!(a.spatial==b.spatial && a.z==b.z);
                let (u,v)=(&a.temporal,&b.temporal);
                assert!(u.lo==v.lo && u.ch==v.ch && u.g==v.g && u.valid==v.valid && u.edge==v.edge && u.es==v.es);
                w.retired=Some(b);
            }
        });
    }
}
