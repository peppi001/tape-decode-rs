// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! Validated, portable PAL detail-notch parameters.
use anyhow::{ensure,Result};
use serde::{Deserialize,Serialize};
#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PalBand {
    pub enabled:bool,
    pub center_mhz:f64,
    pub horizontal_width_mhz:f64,
    pub vertical_center:f64,
    pub vertical_width:f64,
    pub strength:f64,
    pub order:i32,
    pub chroma_threshold:f64,
    pub chroma_ramp:f64,
}
impl Default for PalBand {
    fn default()->Self {Self{enabled:true,center_mhz:1.254,horizontal_width_mhz:0.14,
        vertical_center:0.25,vertical_width:0.035,strength:0.99,order:4,
        chroma_threshold:300.0,chroma_ramp:1500.0}}
}
impl PalBand {
    pub fn validate(&self)->Result<()> {
        ensure!((0.2..=4.5).contains(&self.center_mhz),"Center frequency must be 0.2–4.5 MHz");
        ensure!((0.01..=0.5).contains(&self.horizontal_width_mhz),"Horizontal width must be 0.01–0.5 MHz");
        ensure!((0.0..=0.5).contains(&self.vertical_center),"Vertical center must be 0–0.5 cycles/line");
        ensure!((0.005..=0.2).contains(&self.vertical_width),"Vertical width must be 0.005–0.2 cycles/line");
        ensure!((0.0..=0.99).contains(&self.strength),"Strength must be 0–0.99");
        ensure!([2,4,6,8].contains(&self.order),"Order must be 2, 4, 6 or 8");
        ensure!((0.0..=15000.0).contains(&self.chroma_threshold),"Invalid chroma threshold");
        ensure!((1.0..=15000.0).contains(&self.chroma_ramp),"Invalid chroma ramp");
        Ok(())
    }
    pub(crate) fn mask_key(&self)->[u64;6]{[self.center_mhz.to_bits(),self.horizontal_width_mhz.to_bits(),
        self.vertical_center.to_bits(),self.vertical_width.to_bits(),self.strength.to_bits(),self.order as u64]}
}

pub const PAL_HARMONICS:[f64;6]=[0.627,1.254,1.881,2.508,3.135,3.762];

/// Six independently gated notches. Only the second is enabled at factory settings.
#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PalSettings {pub bands:[PalBand;6]}
impl Default for PalSettings {
    fn default()->Self{
        Self{bands:std::array::from_fn(|i|{
            // Provisional line-phase centers for additional bands, not the
            // phase-tracking/temporal parameters of the factory Extreme algorithm.
            let phase=(i+1) as f64/8.0;
            PalBand{enabled:i==1,center_mhz:PAL_HARMONICS[i],vertical_center:phase.min(1.0-phase),
                ..PalBand::default()}
        })}
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyPalSettings {
    center_mhz:f64,horizontal_width_mhz:f64,vertical_center:f64,vertical_width:f64,
    strength:f64,order:i32,chroma_threshold:f64,chroma_ramp:f64,
}
impl PalSettings {
    pub fn validate(&self)->Result<()> {
        for (i,b) in self.bands.iter().enumerate(){
            b.validate().map_err(|e|anyhow::anyhow!("H{}: {e}",i+1))?;
        }
        Ok(())
    }
    pub fn from_json(json:&str)->Result<Self>{
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Input {Multi(PalSettings),Legacy(LegacyPalSettings)}
        let p=match serde_json::from_str::<Input>(json)?{
            Input::Multi(p)=>p,
            Input::Legacy(v)=>{
                let mut p=Self::default();
                for b in &mut p.bands{b.enabled=false;}
                let i=PAL_HARMONICS.iter().enumerate().min_by(|(_,a),(_,b)|
                    (**a-v.center_mhz).abs().total_cmp(&(**b-v.center_mhz).abs())).map(|(i,_)|i).unwrap();
                p.bands[i]=PalBand{enabled:true,center_mhz:v.center_mhz,horizontal_width_mhz:v.horizontal_width_mhz,
                    vertical_center:v.vertical_center,vertical_width:v.vertical_width,strength:v.strength,
                    order:v.order,chroma_threshold:v.chroma_threshold,chroma_ramp:v.chroma_ramp};
                p
            }
        };
        p.validate()?;Ok(p)
    }
}
