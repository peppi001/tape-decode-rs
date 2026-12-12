// Imported from peppi001/vhs-crosshatch-fix at 15ea03dcc769e2f9463f65cf06be6167ee2e29da.
//! Conservative, edge-local cancellation of the measured post-edge luma ringing.
//! Match a damped bipolar residual only after strong, isolated horizontal
//! transitions. No global low-pass, sharpening or recursive feedback.
use super::{Geometry,FieldMeta,valid_row};
use anyhow::{ensure,Result};
use rayon::prelude::*;
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,PartialEq,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct DeringingSettings {
    pub enabled:bool,
    pub strength:f64,
    pub radius:usize,
    pub edge_threshold:f64,
    pub detail_protection:f64,
    pub auto_amplitude:bool,
    pub rebound_fraction:f64,
    // Optional longer, text-compatible post-edge correction.
    pub fine_text:bool,
    pub positive_strength:f64,
    pub negative_strength:f64,
    pub rebound_delay:f64,
    pub decay_length:usize,
    pub pre_ringing:bool,
    pub pre_strength:f64,
    pub pre_delay:f64,
    pub pre_radius:usize,
    pub overlap:bool,
}
impl Default for DeringingSettings{
    fn default()->Self{Self{enabled:false,strength:0.85,radius:20,edge_threshold:4000.0,
        detail_protection:0.5,auto_amplitude:true,rebound_fraction:0.16,
        fine_text:false,positive_strength:0.35,negative_strength:0.85,rebound_delay:13.0,decay_length:28,
        pre_ringing:false,pre_strength:0.70,pre_delay:12.0,pre_radius:24,overlap:false}}
}
impl DeringingSettings{
    pub fn validate(&self)->Result<()>{
        ensure!((0.0..=1.0).contains(&self.strength),"Deringing strength must be 0–1");
        ensure!((12..=40).contains(&self.radius),"Deringing radius must be 12–40 samples at PAL rate");
        ensure!((1000.0..=20000.0).contains(&self.edge_threshold),"Invalid edge threshold");
        ensure!((0.0..=1.0).contains(&self.detail_protection),"Detail protection must be 0–1");
        ensure!((0.01..=0.30).contains(&self.rebound_fraction),"Invalid rebound amplitude");
        for v in [self.positive_strength,self.negative_strength]{ensure!((0.0..=1.0).contains(&v),"Rebound strength must be 0–1");}
        ensure!((8.0..=24.0).contains(&self.rebound_delay),"Rebound delay must be 8–24 PAL-equivalent samples");
        ensure!((16..=48).contains(&self.decay_length),"Decay length must be 16–48 PAL-equivalent samples");
        ensure!((0.0..=1.0).contains(&self.pre_strength),"Pre-ringing strength must be 0–1");
        ensure!((7.0..=22.0).contains(&self.pre_delay),"Pre-ringing delay must be 7–22 PAL-equivalent samples");
        ensure!((16..=40).contains(&self.pre_radius),"Pre-ringing radius must be 16–40 PAL-equivalent samples");
        Ok(())
    }
    pub fn from_json(s:&str)->Result<Self>{let p:Self=serde_json::from_str(s)?;p.validate()?;Ok(p)}
    pub fn active(&self)->bool{self.enabled&&(self.strength>0.0||(self.fine_text&&(self.positive_strength>0.0||self.negative_strength>0.0))||(self.pre_ringing&&self.pre_strength>0.0)||(self.overlap&&(self.pre_strength>0.0||self.positive_strength>0.0||self.negative_strength>0.0)))}
}
fn mean(a:&[f64])->f64{a.iter().sum::<f64>()/a.len() as f64}
fn span(a:&[f64])->f64{
    let (lo,hi)=a.iter().fold((f64::INFINITY,f64::NEG_INFINITY),|(lo,hi),&v|(lo.min(v),hi.max(v)));
    hi-lo
}
pub(crate) fn correct(y:&[u16],m:&FieldMeta,g:&Geometry,p:DeringingSettings)->Vec<u16>{
    if !p.active(){return y.to_vec()}
    let out=if p.strength>0.0{short_rebound(y,m,g,p)}else{y.to_vec()};
    let out=if p.fine_text&&(p.positive_strength>0.0||p.negative_strength>0.0){fine_rebound(&out,m,g,p)}else{out};
    if p.pre_ringing||p.overlap{bidirectional(&out,m,g,p)}else{out}
}
fn short_rebound(y:&[u16],m:&FieldMeta,g:&Geometry,p:DeringingSettings)->Vec<u16>{
    // Settings are expressed in PAL-equivalent samples to preserve the
    // temporal scale at NTSC's lower sample rate.
    let radius=((p.radius as f64*g.sample_rate/17_734_375.0).round() as usize).max(10);
    let scale=radius as f64/20.0;
    let start=(5.0*scale).round().max(3.0) as usize;
    let peak_window=(8.0*scale).round().max(4.0) as usize;
    let gauss=|x:f64,mu:f64,sigma:f64|(-0.5*((x-mu)/sigma).powi(2)).exp();
    let template:Vec<f64>=(start..=radius).map(|t|{
        let x=t as f64/scale;
        (-gauss(x,8.0,1.8)+0.4*gauss(x,12.5,1.6)-0.18*gauss(x,16.0,1.4))
            *((t-start+1) as f64/(2.0*scale)).min(1.0)
            *((radius-t+1) as f64/(3.0*scale)).min(1.0)
    }).collect();
    let energy=template.iter().map(|q|q*q).sum::<f64>();
    let (top,bottom)=g.bounds();
    let mut out=y.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,dst)|{
        // Preserve the vertical transition/blanking, protected dropout rows
        // and a generous horizontal margin around active video.
        if r<top+6||r>=bottom-6||!valid_row(m,r){return}
        let row=&y[r*g.width..(r+1)*g.width];
        let mut s=vec![0.0;g.width];
        for x in g.x0+1..g.x1-1{s[x]=(row[x-1] as f64+2.0*row[x] as f64+row[x+1] as f64)*0.25;}
        let mut d=vec![0.0;g.width];
        for x in g.x0+2..g.x1-2{d[x]=(s[x+1]-s[x-1])*0.5;}
        let margin=radius+8;
        let mut correction=vec![0.0_f64;g.width];
        let mut confidence=vec![0.0_f64;g.width];
        let min_coherence=0.20+0.30*p.detail_protection;
        let max_span=0.45-0.20*p.detail_protection;
        for x in g.x0+margin..g.x1-margin{
            let slope=d[x].abs();
            if slope<550.0||d[x-peak_window..=x+peak_window].iter().any(|v|v.abs()>slope){continue}
            // Break exact ties in favor of the first edge candidate.
            if d[x-peak_window..x].iter().any(|v|v.abs()==slope){continue}
            let left=&s[x-radius-6..=x-radius];
            let right=&s[x+radius+1..x+radius+8];
            let lo=mean(left);let hi=mean(right);
            let a=hi-lo;let amp=a.abs();
            if amp<p.edge_threshold||d[x]*a<=0.0||slope<amp*0.08{continue}
            if span(left)>amp*max_span||span(right)>amp*max_span{continue}
            if (s[x-start]-lo).abs()>amp*0.35||(s[x+start]-hi).abs()>amp*0.35{continue}
            let sign=a.signum();
            let (mut projection,mut residual_energy)=(0.0,0.0);
            let (mut positive,mut npositive)=(0.0,0usize);
            for (j,&q) in template.iter().enumerate(){
                let t=start+j;
                let v=(row[x+t] as f64-hi)*sign;
                projection+=v*q;residual_energy+=v*v;
                if (11.0..=14.0).contains(&(t as f64/scale)){positive+=v;npositive+=1;}
            }
            let estimate=projection/energy;
            if estimate<amp*0.035||estimate>amp*0.40||npositive==0||positive/(npositive as f64) < -amp*0.015{continue}
            let coherence=projection/(residual_energy*energy).sqrt().max(1e-12);
            if coherence<min_coherence{continue}
            let gate=((coherence-min_coherence)/0.25).clamp(0.0,1.0);
            let amplitude=if p.auto_amplitude{estimate.min(amp*0.25)}else{(amp*p.rebound_fraction).min(estimate*1.25)};
            for (j,&q) in template.iter().enumerate(){
                let ix=x+start+j;
                // Overlapping candidates never stack their corrections.
                if gate>confidence[ix]{
                    confidence[ix]=gate;
                    correction[ix]=p.strength*amplitude*gate*sign*q;
                }
            }
        }
        for x in g.x0..g.x1{
            if correction[x]!=0.0{dst[x]=(row[x] as f64-correction[x]).round_ties_even().clamp(0.0,65535.0) as u16;}
        }
    });
    out
}

/// Long post-edge rebound, with a local pre-edge peak instead of a wide
/// foreground plateau. The next strong edge vetoes the correction, and the
/// correction is limited to the measured residual on each sample.
fn fine_rebound(y:&[u16],m:&FieldMeta,g:&Geometry,p:DeringingSettings)->Vec<u16>{
    let scale=g.sample_rate/17_734_375.0;
    let delay=p.rebound_delay*scale;
    let radius=(p.decay_length as f64*scale).round().max(12.0) as usize;
    let start=(4.0*scale).round().max(3.0) as usize;
    let pre=(12.0*scale).round().max(8.0) as usize;
    let tail=(8.0*scale).round().max(6.0) as usize;
    let gauss=|t:f64,mu:f64,sigma:f64|(-0.5*((t-mu)/sigma).powi(2)).exp();
    let shapes:Vec<(f64,f64)>=(start..=radius).map(|t|{
        let t=t as f64;
        (gauss(t,delay,2.3*scale),
         0.65*gauss(t,delay-5.0*scale,1.8*scale)+0.35*gauss(t,delay+8.0*scale,2.0*scale))
    }).collect();
    // A window too short to contain the selected lobe is a safe no-op.
    if delay+3.0*scale>radius as f64{return y.to_vec()}
    let (top,bottom)=g.bounds();
    let mut out=y.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,dst)|{
        if r<top+6||r>=bottom-6||!valid_row(m,r){return}
        let row=&y[r*g.width..(r+1)*g.width];
        let mut s=vec![0.0;g.width];
        let mut d=vec![0.0;g.width];
        for x in g.x0+1..g.x1-1{s[x]=(row[x-1] as f64+2.0*row[x] as f64+row[x+1] as f64)*0.25;}
        for x in g.x0+2..g.x1-2{d[x]=(s[x+1]-s[x-1])*0.5;}
        let mut correction=vec![0.0_f64;g.width];
        let mut confidence=vec![0.0_f64;g.width];
        let min_coherence=0.50+0.20*p.detail_protection;
        for x in g.x0+pre+2..g.x1-radius-tail-2{
            let slope=d[x].abs();
            if slope<550.0||d[x-2..x].iter().any(|v|v.abs()>=slope)||d[x+1..=x+2].iter().any(|v|v.abs()>slope){continue}
            // Sign is positive for a falling bright edge, negative for a
            // rising dark edge. Work in that orientation, then restore sign.
            let sign=-d[x].signum();
            let right=&s[x+radius+1..=x+radius+tail];
            let base=mean(right);
            let amp=s[x-pre..x-1].iter().map(|v|(v-base)*sign).fold(0.0_f64,f64::max);
            if amp<p.edge_threshold||slope<amp*0.08||span(right)>amp*(0.34-0.14*p.detail_protection){continue}
            if (s[x+start]-base).abs()>amp*0.30{continue}
            if d[x+start..=x+radius].iter().any(|v|v.abs()>amp*(0.20-0.06*p.detail_protection)){continue}
            let(mut ne,mut nd,mut ve,mut pe,mut pd)=(0.0_f64,0.0_f64,0.0_f64,0.0_f64,0.0_f64);
            for (j,&(n,q)) in shapes.iter().enumerate(){
                let v=(s[x+start+j]-base)*sign;
                if n>0.22 {ne+=n*n;nd-=v*n;ve+=v*v;}
                else if q>0.15{pe+=q*q;pd+=v*q;}
            }
            if ne<=0.0||ve<=0.0{continue}
            let estimate=nd/ne;
            let coherence=nd/(ne*ve).sqrt();
            if estimate<amp*0.022||estimate>amp*0.25||coherence<min_coherence{continue}
            let gate=((coherence-min_coherence)/0.25).clamp(0.0,1.0);
            let na=if p.auto_amplitude{estimate}else{(amp*p.rebound_fraction).min(estimate*1.25)};
            let pa=if pe>0.0{(pd/pe).clamp(0.0,amp*0.15)}else{0.0};
            let (ps,ns)=if sign>0.0{(p.positive_strength,p.negative_strength)}else{(p.negative_strength,p.positive_strength)};
            for (j,&(n,q)) in shapes.iter().enumerate(){
                let ix=x+start+j;
                let v=(row[ix] as f64)-base;
                let mut c=sign*(pa*q*ps-na*n*ns)*gate;
                if c*v<=0.0{continue}
                c=c.signum()*c.abs().min(v.abs());
                c*=((j+1) as f64/2.0).min(1.0)*((radius-start-j+1) as f64/3.0).min(1.0);
                if gate>confidence[ix]{confidence[ix]=gate;correction[ix]=c;}
            }
        }
        for x in g.x0..g.x1{if correction[x]!=0.0{dst[x]=(row[x] as f64-correction[x]).round_ties_even().clamp(0.0,65535.0) as u16;}}
    });
    out
}


#[derive(Clone,Copy)]
struct Edge {x:usize,sign:f64,amp:f64}
fn gaussian(x:f64,center:f64,width:f64)->f64{(-0.5*((x-center)/width).powi(2)).exp()}
fn pre_shape(t:f64,p:DeringingSettings)->f64{
    if t<5.0||t>p.pre_radius as f64{return 0.0}
    let fade=((t-4.0)/2.0).min(1.0)*((p.pre_radius as f64-t+1.0)/3.0).min(1.0);
    fade*(gaussian(t,p.pre_delay,2.4)-0.50*gaussian(t,p.pre_delay+7.0,2.2))
}
fn post_shape(t:f64,p:DeringingSettings)->f64{
    if t<4.0||t>p.decay_length as f64{return 0.0}
    let fade=((t-3.0)/2.0).min(1.0)*((p.decay_length as f64-t+1.0)/3.0).min(1.0);
    fade*(0.65*gaussian(t,p.rebound_delay-5.0,1.8)-gaussian(t,p.rebound_delay,2.3)+0.35*gaussian(t,p.rebound_delay+8.0,2.0))
}
/// Bounded two-template regression with a constant local background.
/// Reject ambiguous pairs instead of subtracting an image feature.
fn fit_gap(v:&[f64],a:&[f64],b:&[f64],limit:f64)->Option<(f64,f64,f64,f64)>{
    let (mv,ma,mb)=(mean(v),mean(a),mean(b));
    let(mut aa,mut bb,mut ab,mut av,mut bv,mut vv)=(0.0,0.0,0.0,0.0,0.0,0.0);
    for i in 0..v.len(){
        let (x,y,z)=(a[i]-ma,b[i]-mb,v[i]-mv);
        aa+=x*x;bb+=y*y;ab+=x*y;av+=x*z;bv+=y*z;vv+=z*z;
    }
    if aa<0.08||bb<0.08||vv<1.0{return None}
    if aa*bb-ab*ab<0.08*aa*bb{return None}
    let ridge=0.025*(aa+bb);
    let mut w=0.0_f64;
    let mut u=0.0_f64;
    for _ in 0..12{
        u=((av-ab*w)/(aa+ridge)).clamp(0.0,limit);
        w=((bv-ab*u)/(bb+ridge)).clamp(0.0,limit);
    }
    let base=mv-u*ma-w*mb;
    let err:f64=(0..v.len()).map(|i|(v[i]-base-u*a[i]-w*b[i]).powi(2)).sum();
    Some((base,u,w,(1.0-err/vv).clamp(0.0,1.0)))
}
/// Fit only remaining residuals after existing post-edge stages.
/// Do not modify the cores of detected edges.
fn bidirectional(y:&[u16],m:&FieldMeta,g:&Geometry,p:DeringingSettings)->Vec<u16>{
    let scale=g.sample_rate/17_734_375.0;
    let core=(4.0*scale).ceil().max(3.0) as usize;
    let reach=(p.pre_radius as f64*scale).round().max(10.0) as usize;
    let tail=(8.0*scale).round().max(6.0) as usize;
    let (top,bottom)=g.bounds();
    let pre:Vec<f64>=(0..=reach).map(|t|pre_shape(t as f64/scale,p)).collect();
    let (min_gap,max_gap)=((14.0*scale).ceil() as usize,(48.0*scale).round() as usize);
    let post:Vec<f64>=(0..=max_gap).map(|t|post_shape(t as f64/scale,p)).collect();
    let mut out=y.to_vec();
    out.par_chunks_mut(g.width).enumerate().for_each(|(r,dst)|{
        if r<top+6||r>=bottom-6||!valid_row(m,r){return}
        let row=&y[r*g.width..(r+1)*g.width];
        let mut s=vec![0.0;g.width];let mut d=vec![0.0;g.width];
        for x in g.x0+1..g.x1-1{s[x]=(row[x-1] as f64+2.0*row[x] as f64+row[x+1] as f64)*0.25;}
        for x in g.x0+2..g.x1-2{d[x]=(s[x+1]-s[x-1])*0.5;}
        let mut edges=Vec::<Edge>::new();
        for x in g.x0+core+2..g.x1-core-2{
            let slope=d[x].abs();
            if slope<550.0||d[x-2..x].iter().any(|v|v.abs()>=slope)||d[x+1..=x+2].iter().any(|v|v.abs()>slope){continue}
            let amp=(s[x+core]-s[x-core]).abs();
            if amp<p.edge_threshold||slope<amp*0.08||(s[x+core]-s[x-core])*d[x]<=0.0{continue}
            edges.push(Edge{x,sign:d[x].signum(),amp});
        }
        let mut changed=vec![false;g.width];
        let mut correction=vec![0.0_f64;g.width];
        // Fit both templates against one local background in a narrow gap.
        if p.overlap{
            for pair in edges.windows(2){
                let (l,h)=(pair[0],pair[1]);let gap=h.x-l.x;
                if l.sign==h.sign||gap<min_gap||gap>max_gap||gap<=2*core+4{continue}
                let amp=l.amp.min(h.amp);
                if l.amp.max(h.amp)>2.0*amp{continue}
                let sign=h.sign;
                let lo=l.x+core;let hi=h.x-core;
                let v:Vec<_>=(lo..=hi).map(|x|s[x]*sign).collect();
                if span(&v)>amp*(0.30-0.10*p.detail_protection){continue}
                let a:Vec<_>=(lo..=hi).map(|x|post[x-l.x]).collect();
                let b:Vec<_>=(lo..=hi).map(|x|pre.get(h.x-x).copied().unwrap_or(0.0)).collect();
                let Some((base,u,w,fit))=fit_gap(&v,&a,&b,amp*0.18)else{continue};
                let threshold=0.45+0.20*p.detail_protection;
                if fit<threshold||(u+w)<amp*0.015{continue}
                let gate=((fit-threshold)/0.25).clamp(0.0,1.0);
                for (i,x) in (lo..=hi).enumerate(){
                    let post_value=sign*u*a[i];
                    let post_strength=if post_value>=0.0{p.positive_strength}else{p.negative_strength};
                    let c=(post_value*post_strength+sign*w*b[i]*p.pre_strength)*gate;
                    let residual=row[x] as f64-base*sign;
                    let fade=((x-lo+1) as f64/2.0).min(1.0)*((hi-x+1) as f64/2.0).min(1.0);
                    if c*residual>0.0{
                        correction[x]=c.signum()*c.abs().min(residual.abs()).min(amp*0.12)*fade;
                    }
                    changed[x]=true;
                }
            }
        }
        if p.pre_ringing&&p.pre_strength>0.0&&p.pre_delay*scale+3.0*scale<=reach as f64{
            for (i,e) in edges.iter().enumerate(){
                let x=e.x;
                if x<g.x0+reach+tail+2||x+core>=g.x1-1{continue}
                if i>0&&x-edges[i-1].x<=reach+tail{continue}
                let baseline=&s[x-reach-tail..x-reach];
                let base=mean(baseline);
                let amp=(s[x+core]-base)*e.sign;
                if amp<p.edge_threshold||span(baseline)>amp*(0.25-0.10*p.detail_protection){continue}
                let(mut q2,mut qv,mut v2)=(0.0,0.0,0.0);
                for t in core..=reach{
                    let q=pre[t];if q.abs()<0.08{continue}
                    let v=(s[x-t]-base)*e.sign;
                    q2+=q*q;qv+=q*v;v2+=v*v;
                }
                if q2<0.1||v2<1.0{continue}
                let a=qv/q2;let coherence=qv/(q2*v2).sqrt();
                let threshold=0.50+0.20*p.detail_protection;
                if a<amp*0.008||a>amp*0.18||coherence<threshold{continue}
                let gate=((coherence-threshold)/0.25).clamp(0.0,1.0);
                for t in core..=reach{
                    let k=x-t;if changed[k]{continue}
                    let c=e.sign*a*pre[t]*p.pre_strength*gate;
                    let residual=row[k] as f64-base;
                    if c*residual>0.0{correction[k]=c.signum()*c.abs().min(residual.abs()).min(amp*0.10);}
                }
            }
        }
        for e in edges{for x in e.x-core..=e.x+core{correction[x]=0.0;}}
        for x in g.x0..g.x1{
            if correction[x]!=0.0{dst[x]=(row[x] as f64-correction[x]).round_ties_even().clamp(0.0,65535.0) as u16;}
        }
    });
    out
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn custom_motor_pre_ringing_preserves_edge_and_disabled_profiles(){
        let g=Geometry{system:super::super::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let m=FieldMeta::default();
        let p=DeringingSettings{enabled:true,strength:0.0,pre_ringing:true,..Default::default()};
        let clean:Vec<u16>=(0..g.samples()).map(|i|{
            let x=(i%g.width) as f64-500.0;
            (25000.0+10000.0*(1.0+(x/1.5).tanh())).round() as u16
        }).collect();
        let noisy:Vec<u16>=clean.iter().enumerate().map(|(i,&v)|{
            (v as f64+800.0*pre_shape(500.0-(i%g.width) as f64,p)).round() as u16
        }).collect();
        assert_eq!(correct(&clean,&m,&g,p),clean);
        let out=correct(&noisy,&m,&g,p);
        let r=100*g.width;
        assert!(out[r+488]<noisy[r+488]-200);
        assert_eq!(&out[r+496..r+505],&noisy[r+496..r+505]);
        assert_eq!(correct(&noisy,&m,&g,DeringingSettings{pre_ringing:false,..p}),noisy);
        assert_eq!(DeringingSettings::from_json(&serde_json::to_string(&p).unwrap()).unwrap(),p);
    }
    #[test]
    fn custom_motor_joint_gap_fit_recovers_two_bounded_components(){
        let p=DeringingSettings::default();
        let a:Vec<_>=(4..=18).map(|t|post_shape(t as f64,p)).collect();
        let b:Vec<_>=(4..=18).map(|t|pre_shape(22.0-t as f64,p)).collect();
        let v:Vec<_>=a.iter().zip(&b).map(|(&x,&y)|25000.0+600.0*x+800.0*y).collect();
        let (base,u,w,fit)=fit_gap(&v,&a,&b,2000.0).unwrap();
        assert!((base-25000.0).abs()<100.0);
        assert!((u-600.0).abs()<150.0&&(w-800.0).abs()<150.0&&fit>0.95);
        assert!(fit_gap(&v,&a,&a,2000.0).is_none());
    }
    #[test]
    fn custom_motor_narrow_text_shadow_and_legacy_settings(){
        let g=Geometry{system:super::super::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let m=FieldMeta::default();
        let p=DeringingSettings{enabled:true,strength:0.0,fine_text:true,..Default::default()};
        let clean:Vec<u16>=(0..g.samples()).map(|i|{
            let x=(i%g.width) as f64;
            (25000.0+10000.0*((x-490.0).tanh()-(x-500.0).tanh())).round() as u16
        }).collect();
        let noisy:Vec<u16>=clean.iter().enumerate().map(|(i,&v)|{
            let t=(i%g.width) as f64-500.0;
            (v as f64-1800.0*(-0.5*((t-13.0)/2.3).powi(2)).exp()).round() as u16
        }).collect();
        assert_eq!(correct(&clean,&m,&g,p),clean);
        let out=correct(&noisy,&m,&g,p);
        let r=100*g.width;
        assert!(out[r+513]>noisy[r+513]+500);
        assert!(out[r+513]<=clean[r+513]);
        assert_eq!(&out[r+485..r+504],&noisy[r+485..r+504]);
        assert_eq!(correct(&noisy,&m,&g,DeringingSettings{fine_text:false,..p}),noisy);
        let legacy=r#"{"enabled":true,"strength":0.85,"radius":20,"edge_threshold":4000.0,"detail_protection":0.5,"auto_amplitude":true,"rebound_fraction":0.16}"#;
        let old=DeringingSettings::from_json(legacy).unwrap();
        assert!(!old.fine_text);assert_eq!(old.strength,0.85);
    }
    #[test]
    fn custom_motor_bypass_clean_edge_and_cancel_bipolar_rebound(){
        let g=Geometry{system:super::super::System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let m=FieldMeta{dropouts:super::super::Dropouts{field_line:vec![120]},..Default::default()};
        let p=DeringingSettings{enabled:true,..Default::default()};
        let clean:Vec<u16>=(0..g.samples()).map(|i|{
            let x=(i%g.width) as f64-500.0;
            (25000.0+20000.0*(0.5+0.5*(x/2.0).tanh())).round() as u16
        }).collect();
        let noisy:Vec<u16>=clean.iter().enumerate().map(|(i,&v)|{
            let t=(i%g.width) as f64-500.0;
            let gauss=|mu:f64,sigma:f64|(-0.5*((t-mu)/sigma).powi(2)).exp();
            (v as f64+3000.0*(-gauss(8.0,1.8)+0.4*gauss(12.5,1.6)-0.18*gauss(16.0,1.4))).round() as u16
        }).collect();
        assert_eq!(correct(&noisy,&m,&g,DeringingSettings::default()),noisy);
        assert_eq!(correct(&clean,&m,&g,p),clean);
        let out=correct(&noisy,&m,&g,p);
        let r=100*g.width;
        let mse=|v:&[u16]|(505..521).map(|x|(v[r+x] as f64-clean[r+x] as f64).powi(2)).sum::<f64>();
        assert!(mse(&out)<mse(&noisy)*0.6);
        for i in 0..g.samples(){let r=i/g.width;let x=i%g.width;if r<29||r>=304||x<505||x>520||!valid_row(&m,r){assert_eq!(out[i],noisy[i]);}}
        assert_eq!(DeringingSettings::from_json(&serde_json::to_string(&p).unwrap()).unwrap(),p);
    }
}
