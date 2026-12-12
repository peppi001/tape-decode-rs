// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! Optional phase-preserving chroma alignment and bounded edge enhancement.
//! Separate upconverted 4-fsc chroma only. Sync, burst and protected rows
//! remain untouched. Operate along the four carrier-phase sample lanes.
use super::{Geometry,FieldMeta,valid_row};
use anyhow::{ensure,Result};
use rayon::prelude::*;
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChromaSettings {
    pub enabled:bool,
    /// Positive values move the color image to the right.
    pub horizontal_shift:f64,
    pub edge_strength:f64,
    /// Radius in microseconds, converted to whole carrier periods.
    pub edge_radius_us:f64,
}
impl Default for ChromaSettings {
    fn default()->Self{Self{enabled:false,horizontal_shift:-2.75,edge_strength:0.0,edge_radius_us:0.6}}
}
impl ChromaSettings{
    pub fn validate(&self)->Result<()>{
        ensure!((-64.0..=64.0).contains(&self.horizontal_shift),"Chroma shift must be -64 to +64 samples");
        ensure!((0.0..=1.0).contains(&self.edge_strength),"Chroma edge strength must be 0–1");
        ensure!((0.2..=2.0).contains(&self.edge_radius_us),"Chroma edge radius must be 0.2–2 microseconds");
        Ok(())
    }
    pub fn from_json(s:&str)->Result<Self>{let p:Self=serde_json::from_str(s)?;p.validate()?;Ok(p)}
    pub fn active(&self)->bool{self.enabled&&(self.horizontal_shift!=0.0||self.edge_strength>0.0)}
}
// All rows share the same horizontal interpolation coordinates. Precompute
// them once per field. Preserve the exact interpolation and fade arithmetic.
#[derive(Clone,Copy)]
struct Lane {a:usize,b:usize,w:f64,fade:f64}
fn lane(x:usize,shift:f64,x0:usize,x1:usize)->Lane{
    let first=x0+(x+4-x0)%4;
    let last=x1-1-(x1-1+4-x%4)%4;
    let pos=(x as f64-shift).clamp(first as f64,last as f64);
    let t=(pos-first as f64)/4.0;
    let a=first+4*t.floor() as usize;
    let b=(a+4).min(last);
    let w=t.fract();
    let fade=((x-x0).min(x1-1-x) as f64/12.0).min(1.0);
    Lane{a,b,w,fade}
}
#[inline]
fn interpolate(row:&[u16],l:Lane)->f64{
    row[l.a] as f64+(row[l.b] as f64-row[l.a] as f64)*l.w
}
pub(crate) fn correct(c:&[u16],m:&FieldMeta,g:&Geometry,p:ChromaSettings)->Vec<u16>{
    if !p.active(){return c.to_vec()}
    let (top,bottom)=g.bounds();
    let radius=((p.edge_radius_us*g.sample_rate/1e6/4.0).round() as usize).max(1)*4;
    let lanes:Vec<_>=(g.x0..g.x1).map(|x|lane(x,p.horizontal_shift,g.x0,g.x1)).collect();
    let mut out=c.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,dst)|{
        if r<top||r>=bottom||!valid_row(m,r){return}
        let row=&c[r*g.width..(r+1)*g.width];
        let row_fade=((r-top).min(bottom-1-r) as f64/6.0).min(1.0);
        if p.edge_strength==0.0 {
            // Common shift-only preset: no row scratch buffer or second pass.
            for (x,&l) in (g.x0..g.x1).zip(&lanes){
                let value=interpolate(row,l);
                let fade=row_fade*l.fade;
                dst[x]=(row[x] as f64+fade*(value-row[x] as f64)).round_ties_even().clamp(0.0,65535.0) as u16;
            }
            return;
        }
        let mut shifted=vec![0.0;g.width];
        for (x,&l) in (g.x0..g.x1).zip(&lanes){shifted[x]=interpolate(row,l);}
        for x in g.x0..g.x1{
            let v=shifted[x];
            let mut value=v;
            if p.edge_strength>0.0{
                // Same-phase symmetric unsharp mask, bounded by local
                // extrema to avoid introducing new amplitude overshoot.
                let first=g.x0+(x+4-g.x0)%4;
                let last=g.x1-1-(g.x1-1+4-x%4)%4;
                let a=shifted[x.saturating_sub(radius).max(first)];
                let b=shifted[(x+radius).min(last)];
                let mid=(a+2.0*v+b)*0.25;
                value=(v+p.edge_strength*(v-mid)*2.0).clamp(a.min(b).min(v),a.max(b).max(v));
            }
            let fade=row_fade*lanes[x-g.x0].fade;
            dst[x]=(row[x] as f64+fade*(value-row[x] as f64)).round_ties_even().clamp(0.0,65535.0) as u16;
        }
    });
    out
}

#[cfg(test)]
mod tests{
    use super::*;
    use super::super::{System,Dropouts};
    #[test]
    fn custom_motor_shift_preserves_carrier_phase_and_protected_samples(){
        for system in [System::PAL,System::NTSC]{
            let g=match system{
                System::PAL=>Geometry{system,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107},
                System::NTSC=>Geometry{system,width:910,height:263,sample_rate:14318181.818,x0:134,x1:894},
            };
            let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
            let c:Vec<u16>=(0..g.samples()).map(|i|{
                let x=i%g.width;
                let amp=if x>=500{8000}else{2000};
                (32767+[amp,amp/2,-amp,-amp/2][x%4]) as u16
            }).collect();
            assert_eq!(correct(&c,&m,&g,ChromaSettings::default()),c);
            let p=ChromaSettings{enabled:true,horizontal_shift:-12.0,..Default::default()};
            let out=correct(&c,&m,&g,p);
            for x in 460..540{assert_eq!(out[100*g.width+x],c[100*g.width+x+12]);}
            assert_ne!(out,c);
            let (top,bottom)=g.bounds();
            for i in 0..g.samples(){
                let r=i/g.width;let x=i%g.width;
                if r<top||r>=bottom||x<=g.x0||x>=g.x1-1||!valid_row(&m,r){assert_eq!(out[i],c[i]);}
            }
            let constant:Vec<u16>=(0..g.samples()).map(|i|[40767,36767,24767,28767][(i%g.width)%4]).collect();
            let p=ChromaSettings{enabled:true,horizontal_shift:3.25,edge_strength:1.0,..Default::default()};
            assert_eq!(correct(&constant,&m,&g,p),constant);
            assert_eq!(ChromaSettings::from_json(&serde_json::to_string(&p).unwrap()).unwrap(),p);
        }
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;
    #[test]
    fn custom_motor_bounded_edge_enhancement_steepens_soft_transition() {
        let g=Geometry{system:super::super::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let m=FieldMeta::default();
        let c:Vec<u16>=(0..g.samples()).map(|i|{
            let x=i%g.width;
            let t=((x as f64-500.0)/24.0).clamp(-1.0,1.0);
            let amp=2000.0+6000.0*(0.5+0.5*t.sin()/1.0_f64.sin());
            (32767.0+[amp,amp/2.0,-amp,-amp/2.0][x%4]).round() as u16
        }).collect();
        let p=ChromaSettings{enabled:true,horizontal_shift:0.0,edge_strength:0.8,edge_radius_us:1.0,..Default::default()};
        let out=correct(&c,&m,&g,p);
        let row=100*g.width;
        assert!(out[row+516]>c[row+516]);
        assert!(out[row+484]<c[row+484]);
        for x in 460..540{
            let v=out[row+x];
            let phase=x%4;
            let (lo,hi)=match phase{0=>(34767,40767),1=>(33767,36767),2=>(24767,30767),_=>(28767,31767)};
            assert!((lo..=hi).contains(&v));
        }
    }
}

#[cfg(test)]
fn reference_lane_sample(row:&[u16],x:usize,shift:f64,x0:usize,x1:usize)->f64{
    // Interpolate at x-shift using only samples with the same carrier phase
    // as x. At 4-fsc these samples are four positions apart.
    let first=x0+(x+4-x0)%4;
    let last=x1-1-(x1-1+4-x%4)%4;
    let pos=(x as f64-shift).clamp(first as f64,last as f64);
    let t=(pos-first as f64)/4.0;
    let a=first+4*t.floor() as usize;
    let b=(a+4).min(last);
    let w=t.fract();
    row[a] as f64+(row[b] as f64-row[a] as f64)*w
}
#[cfg(test)]
fn reference_correct(c:&[u16],m:&FieldMeta,g:&Geometry,p:ChromaSettings)->Vec<u16>{
    if !p.active(){return c.to_vec()}
    let (top,bottom)=g.bounds();
    let radius=((p.edge_radius_us*g.sample_rate/1e6/4.0).round() as usize).max(1)*4;
    let mut out=c.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,dst)|{
        if r<top||r>=bottom||!valid_row(m,r){return}
        let row=&c[r*g.width..(r+1)*g.width];
        let mut shifted=vec![0.0;g.width];
        for x in g.x0..g.x1{shifted[x]=reference_lane_sample(row,x,p.horizontal_shift,g.x0,g.x1);}
        for x in g.x0..g.x1{
            let v=shifted[x];
            let mut value=v;
            if p.edge_strength>0.0{
                // Same-phase symmetric unsharp mask, bounded by local
                // extrema to avoid introducing new amplitude overshoot.
                let first=g.x0+(x+4-g.x0)%4;
                let last=g.x1-1-(g.x1-1+4-x%4)%4;
                let a=shifted[x.saturating_sub(radius).max(first)];
                let b=shifted[(x+radius).min(last)];
                let mid=(a+2.0*v+b)*0.25;
                value=(v+p.edge_strength*(v-mid)*2.0).clamp(a.min(b).min(v),a.max(b).max(v));
            }
            let fade=((r-top).min(bottom-1-r) as f64/6.0).min(1.0)*
                ((x-g.x0).min(g.x1-1-x) as f64/12.0).min(1.0);
            dst[x]=(row[x] as f64+fade*(value-row[x] as f64)).round_ties_even().clamp(0.0,65535.0) as u16;
        }
    });
    out
}

#[cfg(test)]
#[test]
fn optimized_alignment_is_bit_identical_to_original() {
    use super::{System,Dropouts};
    for system in [System::PAL,System::NTSC]{
        let g=match system{
            System::PAL=>Geometry{system,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107},
            System::NTSC=>Geometry{system,width:910,height:263,sample_rate:14318181.818,x0:134,x1:894},
        };
        let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
        let c:Vec<u16>=(0..g.samples()).map(|i|((i*7919+(i/g.width)*113)%65536) as u16).collect();
        for (shift,edge) in [(-2.75,0.0),(0.0,0.8),(3.25,1.0),(-64.0,0.0),(64.0,0.0)]{
            let p=ChromaSettings{enabled:true,horizontal_shift:shift,edge_strength:edge,..Default::default()};
            assert_eq!(correct(&c,&m,&g,p),reference_correct(&c,&m,&g,p));
        }
    }
}
