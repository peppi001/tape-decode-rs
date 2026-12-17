//! Test both precisions on the same ordered fields, including temporal history.
use super::*;

fn config()->Config{
    Config{
        settings:Settings{preset:Preset::PalExtremeDetail,..Default::default()},
        geometry:Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107},
        spf:800001,chroma:ChromaSettings::default(),deringing:DeringingSettings::default(),fast:None,
    }
}
fn scene(seq:usize)->Field{
    use std::f64::consts::TAU;
    let g=config().geometry;
    let mut field=super::tests::test_field(&g,seq);
    field.corrected_luma=Some((0..g.samples()).map(|i|{
        let x=(i%g.width) as f64;
        let y=(i/g.width) as f64;
        let p=TAU*(x*1.254/17.734375+y*0.25);
        let edge=if x>500.0+(seq%3) as f64 {9500.0}else{-9500.0};
        (32000.0+edge+4800.0*p.cos()+2400.0*(2.0*p).sin()
            +1700.0*(1.5*p+seq as f64).cos()+((i*71)%503) as f64) as u16
    }).collect());
    field.corrected_chroma=Some((0..g.samples()).map(|i|{
        if seq==3 || i%g.width<240 {32767} else {[46767,32767,18767,32767][(i%g.width)%4]}
    }).collect());
    field.inner.info.is_duplicate_field=seq==5;
    field
}
fn run(single:bool,paired:bool,fields:Vec<Field>)->(f64,Vec<Vec<u16>>){
    let mut stream=if single {
        let mut engine=single_precision::Engine::new(config());
        engine.paired=paired;
        Stream(Precision::Single(engine))
    }else{
        let mut engine=Engine::new(config());
        engine.paired=paired;
        Stream(Precision::Full(engine))
    };
    let n=fields.len();
    let mut result=Vec::new();
    let t=Instant::now();
    for field in fields{
        if let Some(f)=stream.push(field).unwrap(){result.push(f);}
    }
    while let Some(f)=stream.pop(){result.push(f);}
    let ms=t.elapsed().as_secs_f64()*1000.0/n as f64;
    assert_eq!(result.len(),n);
    for (i,f) in result.iter().enumerate(){assert_eq!(f.inner.info.seq_no,i+1);}
    (ms,result.iter().map(|f|f.luma().to_vec()).collect())
}
fn compare(a:&[Vec<u16>],b:&[Vec<u16>]){
    let mut peak=0;let mut sum=0.0;let mut count=0usize;let mut changes=0usize;
    let mut edges=[0.0;2];let mut power=[[0.0;2];2];
    for (u,v) in a.iter().zip(b){
        let mut z=[[num_complex::Complex64::default();2];2];
        for i in 0..u.len(){
            let (x,y)=(i%1135,i/1135);
            if !(186..1107).contains(&x)||!(23..310).contains(&y){assert_eq!(u[i],v[i]);continue}
            let d=u[i].abs_diff(v[i]);peak=peak.max(d);
            changes+=usize::from(d!=0);sum+=(d as f64).powi(2);count+=1;
            let phase=std::f64::consts::TAU*(x as f64*1.254/17.734375+y as f64*0.25);
            let carrier=num_complex::Complex64::from_polar(1.0,phase);
            for (j,f) in [u,v].iter().enumerate(){
                if (496..508).contains(&x){edges[j]+=f[i].abs_diff(f[i-1]) as f64;}
                let sample=f[i] as f64-32768.0;
                z[j][0]+=carrier*sample;z[j][1]+=carrier*carrier*sample;
            }
        }
        for j in 0..2{for k in 0..2{power[j][k]+=z[j][k].norm_sqr();}}
    }
    let rms=(sum/count as f64).sqrt();
    let db=|k:usize|10.0*(power[1][k]/power[0][k]).log10();
    eprintln!("Precision: peak {peak}, RMS {rms:.6}, changed {:.5}%, edge delta {:.6}%, residual delta {:.7} / {:.7} dB",
        100.0*changes as f64/count as f64,100.0*(edges[1]/edges[0]-1.0),db(0),db(1));
    assert!(rms<1.0 && peak<=64);
    assert!((edges[1]/edges[0]-1.0).abs()<0.001 && db(0).abs()<0.01 && db(1).abs()<0.01);
}
#[test]
#[ignore="Release-mode full PAL correction benchmark"]
fn performance_reference_precision(){
    let pool=rayon::ThreadPoolBuilder::new().num_threads(7).build().unwrap();
    pool.install(||{
        let mut times=[Vec::new(),Vec::new()];
        for i in 0..6usize{
            let mut out=[Vec::new(),Vec::new()];
            for j in [i%2,1-i%2]{
                let (ms,frames)=run(j==1,true,(1..=17).map(scene).collect());
                times[j].push(ms);out[j]=frames;
            }
            if i==0{
                compare(&out[0],&out[1]);
                let (_,serial)=run(true,false,(1..=17).map(scene).collect());
                assert!(out[1]==serial);
            }
        }
        let [a,b]=times.map(|mut v|{v.sort_by(f64::total_cmp);(v[2]+v[3])/2.0});
        eprintln!("PAL correction median: FP64 {a:.3} ms, FP32 {b:.3} ms, {:.3}x",a/b);
    });
}

#[test]
fn preset_defaults_and_overrides(){
    use Preset::*;
    let mode=|preset,fp32,batch|{
        let mut cfg=config();
        cfg.settings.preset=preset;
        match Stream::with_overrides(cfg,fp32,batch).0{
            Precision::Full(e)=>(false,e.paired),
            Precision::Single(e)=>(true,e.paired),
        }
    };
    assert_eq!(mode(PalExtremeDetail,None,None),(true,true));
    assert_eq!(mode(PalExtremeDetail,Some("1"),Some("2")),(true,true));
    assert_eq!(mode(PalExtremeDetail,Some("0"),None),(false,true));
    assert_eq!(mode(PalExtremeDetail,None,Some("1")),(true,false));
    assert_eq!(mode(PalExtremeDetail,Some("0"),Some("1")),(false,false));
    assert_eq!(mode(PalExtreme,Some("1"),Some("2")),(false,true));
    for preset in [PalExtreme,PalDefault,NtscDefault,Off]{
        assert_eq!(mode(preset,None,None),(false,false));
    }
}

#[test]
fn default_detail_matches_explicit_fp32_pair(){
    let decode=|mut stream:Stream|{
        let mut output=Vec::new();
        for seq in 1..=7 {
            if let Some(f)=stream.push(scene(seq)).unwrap(){output.push(f.luma().to_vec());}
        }
        while let Some(f)=stream.pop(){output.push(f.luma().to_vec());}
        assert_eq!(output.len(),7);
        output
    };
    let default=decode(Stream::with_overrides(config(),None,None));
    let explicit=decode(Stream::with_overrides(config(),Some("1"),Some("2")));
    assert!(default==explicit);
}
