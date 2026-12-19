// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! PAL V5 spatial and temporal crosshatch correction.
use super::{valid_row,FieldMeta,Geometry};
use crate::crosshatch::dsp::*;
use num_complex::Complex64 as C;

type Real=f64;
include!("pal_core.rs");
// V4 always runs in double precision, including both SOS passes.
// Phase is measured on the original Y, but prediction uses rounded V3.
pub(super) fn adaptive_pass(y:&[u16],c:&[u16],v:&mut [u16],m:&FieldMeta,g:&Geometry){
    let s=g.shape();
    let ch=analysis_blur_packed(Vec::new(),&mut Vec::new(),&chroma_magnitude_rows(Vec::new(),c,s),s,1.2,5.0);
    let needed=phase_rows(&ch,m,g,3500.0);
    if !needed.iter().any(|&v|v){return}
    let e=masked_envelope(Vec::new(),y,s,1.254/FS,9.0,&needed);
    let (a,unit)=phase_and_unit(Vec::new(),Vec::new(),&e,s);
    let amp=analysis_blur_packed(Vec::new(),&mut Vec::new(),&a,s,1.4,6.0);
    let gate=weights_rows(Vec::new(),&ch,&amp,m,g,3500.0,8500.0,850.0,2300.0);
    let bands=[(1,10.0,0.45),(2,9.0,0.95),(3,7.0,0.90)];
    let ac=bands.map(|(h,_,_)|carrier(s.w,h as f64*1.254/FS));
    let filters=bands.map(|(_,sigma,_)|ComplexRowFilter::new_fft(s.w,sigma,R));
    v.par_chunks_mut(s.w).enumerate().for_each_init(||{
        let scratch:[ComplexRowScratch;3]=std::array::from_fn(|i|filters[i].scratch());
        (vec![C::default();s.w],vec![C::default();s.w],vec![C::default();s.w],
         vec![0.0;s.w],vec![0.0;s.w],Vec::with_capacity(s.w+42),scratch)
    },|(input,env,refs,pred,total,buf,scratch),(r,row)|{
        let start=r*s.w;
        let pg=&gate[start..start+s.w];
        if pg.iter().all(|&v|v==0.0){return}
        total.fill(0.0);
        for (h,&(order,_,k)) in bands.iter().enumerate(){
            for x in 0..s.w{
                refs[x]=ac[h][x].conj()*unit[start+x].powu(order);
                input[x]=refs[x].conj()*row[x] as f64;
            }
            filters[h].apply(input,env,&mut scratch[h]);
            for x in 0..s.w{pred[x]=(env[x]*refs[x]).re*2.0;}
            sos_row(pred,h,buf);
            for x in g.x0..g.x1{total[x]+=k*pg[x]*buf[21+x];}
        }
        for x in g.x0..g.x1{row[x]=u16_round(row[x] as f64-total[x]);}
    });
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
            // V3 starts at line 22 and includes x0. Only V4/V5 mask dropouts.
            for i in 0..s.len(){
                if !(22..310).contains(&(i/s.w)) || !(g.x0..g.x1).contains(&(i%s.w)){
                    assert_eq!(a[i],y[i]);
                }
            }
            assert!(a.iter().zip(&y).any(|(a,b)|a!=b));
            let bypass=prepare_with_strength(&y,&c,&m,&g,0.0,0.0);
            assert_eq!(finish_with_strength(&bypass,&[(&bypass,2)],&g,0.0),y);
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
                let a=prepare_with_strength(&y,&c,&m,&g,1.0,1.0);
                let b=prepare_reusing(&mut w,&y,&c,&m,&g,1.0,1.0);
                assert!(a.spatial==b.spatial && a.z==b.z);
                let (u,v)=(&a.temporal,&b.temporal);
                assert!(u.lo==v.lo && u.ch==v.ch && u.g==v.g && u.valid==v.valid && u.edge==v.edge && u.es==v.es);
                w.retired=Some(b);
            }
        });
    }
}
