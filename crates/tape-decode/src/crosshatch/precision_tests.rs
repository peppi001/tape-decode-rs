//! Test both precisions on the same ordered fields, including temporal history.
use super::*;

fn config()->Config{
    Config{
        settings:Settings{preset:Preset::PalExtreme,..Default::default()},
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
            if !(185..1107).contains(&x)||!(22..310).contains(&y){assert_eq!(u[i],v[i]);continue}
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
    assert_eq!(mode(PalExtreme,None,None),(true,true));
    assert_eq!(mode(PalExtreme,Some("1"),Some("2")),(true,true));
    assert_eq!(mode(PalExtreme,Some("0"),None),(false,true));
    assert_eq!(mode(PalExtreme,None,Some("1")),(true,false));
    assert_eq!(mode(PalExtreme,Some("0"),Some("1")),(false,false));
    for preset in [PalDefault,NtscDefault,Off]{
        assert_eq!(mode(preset,None,None),(false,false));
    }
}

#[test]
fn default_extreme_matches_explicit_fp32_pair(){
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

// CPU reference from vhs_colour_fix_v5_cuda_fusion_async_native.py, mode v5.
// Four line phases across a bright vertical stroke and its left shoulder.
#[test]
fn v5_reference_stroke(){
    let g=config().geometry;
    let mut field=super::tests::test_field(&g,1);
    field.corrected_luma=Some((0..g.samples()).map(|i|{
        let (r,x)=(i/g.width,i%g.width);
        let edge=if (945..951).contains(&x){18000}else{0};
        let signal=[5000,0,-5000,0][r%4]*[1,1,1,1,0,0,0,-1,-1,-1,-1,0,0,0][x%14];
        (25000+edge+((x*331+47*r)%1400) as i32+signal) as u16
    }).collect());
    field.corrected_chroma=Some((0..g.samples()).map(|i|[47267,32767,18267,32767][(i%g.width)%4]).collect());
    let (_,frames)=run(true,true,vec![field]);
    let expected:[u16;208]=
[26222, 23527, 25312, 27536, 24173, 26613, 26973, 25757, 28105, 26942, 24713, 26507, 22972, 23530, 26075, 23812, 26575, 28668, 27172, 28819, 28243, 25788, 30345, 29071, 25205, 41403, 37644, 37273, 39327, 36047, 40312, 27805, 27762, 29842, 27552, 25913, 30106, 29291, 25585, 27225, 24886, 24829, 25020, 22255, 24843, 28109, 25119, 27205, 27107, 25516, 27347, 25802, 25601, 25875, 26022, 26151, 24983, 25417, 26078, 26762, 25748, 25627, 25135, 24664, 23198, 23880, 25152, 26769, 27021, 28304, 28927, 29013, 29055, 27966, 28218, 27659, 25877, 39885, 37495, 36280, 36760, 37501, 40728, 26034, 28452, 28264, 28712, 28998, 29284, 29382, 27768, 27240, 26309, 25071, 22857, 23445, 25081, 26124, 24234, 23444, 24462, 27334, 28160, 27722, 23740, 26815, 25472, 24529, 26911, 25861, 26218, 28557, 25105, 26979, 27787, 23761, 23744, 24397, 23473, 27097, 25449, 25861, 30094, 28120, 27480, 28552, 27361, 29207, 28369, 38639, 38318, 37976, 36591, 39167, 40388, 24891, 30767, 27943, 26950, 28746, 27172, 28126, 28893, 24619, 25705, 25621, 22278, 25254, 24784, 25063, 27977, 26560, 26408, 28298, 24317, 25883, 25898, 26498, 27247, 25629, 25367, 26633, 28909, 29683, 26380, 23622, 22579, 23570, 23437, 23882, 24220, 25497, 26198, 27970, 28720, 28934, 28088, 29097, 29741, 29073, 26908, 40602, 38107, 36859, 37137, 37428, 40160, 25221, 27643, 27405, 27616, 27835, 28650, 28245, 28536, 27802, 26597, 25730, 24145, 24562, 25215, 25915, 25272, 25979, 26433, 26546, 25059, 25025]
    ;
    for (i,&sample) in expected.iter().enumerate(){
        let actual=frames[0][(50+i/52)*g.width+920+i%52];
        assert!(actual.abs_diff(sample)<=4,"sample {i}: got {actual}, reference {sample}");
    }
}
