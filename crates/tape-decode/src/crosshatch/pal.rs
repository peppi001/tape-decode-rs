// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! PAL unified crosshatch correction with one final quantization.
use super::{valid_row,FieldMeta,Geometry};
use crate::crosshatch::dsp::*;
use num_complex::Complex64 as C;
use super::detail::protect_spatial_edges;
type Real=f64;
include!("pal_core.rs");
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
