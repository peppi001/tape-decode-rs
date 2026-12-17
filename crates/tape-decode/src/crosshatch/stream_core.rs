enum Prepared {Bypass,Single(Vec<u16>),Extreme(pal::Prepared)}
struct Entry {
    field:Field,meta:FieldMeta,prepared:Prepared,
    // At most two earlier same-parity fields, at offsets 2 and 4.
    past_similarity:[Option<Vec<Sample>>;2],
}
struct History {loc:u64,meta:FieldMeta,prepared:Prepared}
#[derive(Default)]
struct Timings {fields:usize, prepared_count:usize, stages:[f64;5], prepare:Duration, finish:Duration, deringing:Duration, chroma:Duration}
pub struct Engine {
    pub(super) paired:bool, staged:Option<(Field,FieldMeta)>, second:pal::Workspace,
    workspace:pal::Workspace,config:Config,pending:VecDeque<Entry>,history:VecDeque<History>,timings:Timings}
impl Engine {
    pub fn new(config:Config)->Self {Self{
        paired:config.extreme() && std::env::var("TAPE_DECODE_EXTREME_BATCH").as_deref()==Ok("2"),
        staged:None,second:pal::Workspace::default(),workspace:pal::Workspace::default(),config,pending:VecDeque::new(),history:VecDeque::new(),timings:Timings::default()}}
    pub fn is_empty(&self)->bool {self.staged.is_none() && self.pending.is_empty()}
    /// Average wall time spent in each restoration stage (not CPU time).
    pub fn log_timings(&self) {
        let t=&self.timings;
        if t.fields==0{return;}
        let ms=|d:Duration|d.as_secs_f64()*1000.0/t.fields as f64;
        tracing::info!("Restoration timing ({} fields, ms/field): crosshatch prepare {:.3}, temporal/merge {:.3}, deringing {:.3}, chroma alignment {:.3}",t.fields,t.prepare.as_secs_f64()*1000.0/t.prepared_count.max(t.fields) as f64,ms(t.finish),ms(t.deringing),ms(t.chroma));
        if t.prepared_count>0 {
            let [notch,analysis,spatial,detail,temporal]=t.stages.map(|s|1000.0*s/t.prepared_count as f64);
            tracing::info!("Extreme prepare ({} fields, ms/field): analysis {:.3}, notch {:.3}, spatial {:.3}, detail/mix {:.3}, temporal prep {:.3}, batch {}, FP{}",t.prepared_count,analysis,notch,spatial,detail,temporal,if self.paired{2}else{1},std::mem::size_of::<Sample>()*8);
        }
    }
    pub fn push(&mut self,field:Field)->Result<Option<Field>> {
        let g=&self.config.geometry;let s=&self.config.settings;
        let y=field.luma();
        ensure!(y.len()==g.samples(),"Post-TBC luma field geometry mismatch");
        if s.preset!=Preset::Off||self.config.chroma.active(){
            let c=field.chroma().context("Post-TBC correction received no chroma")?;
            ensure!(c.len()==y.len(),"Post-TBC chroma field geometry mismatch");
        }
        let info=&field.inner.info;
        let meta=FieldMeta{is_first_field:info.is_first_field,is_duplicate_field:info.is_duplicate_field,
            dropouts:Dropouts{field_line:info.drop_outs.as_ref().map(|d|d.field_line.iter().map(|&v|v as usize).collect()).unwrap_or_default()}};
        if self.paired {
            if let Some(first)=self.staged.take(){
                let began=Instant::now();
                let (a,b)=rayon::join(
                    ||Self::prepare_one(&mut self.workspace,first,g,s),
                    ||Self::prepare_one(&mut self.second,(field,meta),g,s));
                self.timings.prepare+=began.elapsed();
                self.enqueue(a);
                self.enqueue(b);
            }else{
                self.staged=Some((field,meta));
            }
            // Never finish a field until its four future neighbors are ready.
            return Ok(if self.pending.len()>4 {self.pop_ready()}else{None});
        }
        let began=Instant::now();
        let prepared=match s.preset {
            Preset::Off=>Prepared::Bypass,
            Preset::PalDefault|Preset::NtscDefault=>{
                // Exact historical fast algorithm; operate on final-sequence
                // fields and unshifted chroma, before independent edge stages.
                if let Some(plan)=&self.config.fast {
                    let c=field.chroma().context("Fast crosshatch received no chroma")?;
                    let mut out=y.to_vec();
                    plan.apply(&mut out,c,g.x0,g.x1,info.drop_outs.as_ref());
                    Prepared::Single(out)
                } else {Prepared::Bypass}
            },
            Preset::PalExtreme|Preset::PalExtremeDetail=>{
                let c=field.chroma().context("Crosshatch Remover received no chroma")?;
                let protect_edges=s.preset==Preset::PalExtremeDetail;
                dsp::with_fft_gaussian(true,||Prepared::Extreme(pal::prepare_reusing(&mut self.workspace,y,c,&meta,g,s.notch as Sample,s.spatial as Sample,protect_edges)))
            },
        };
        self.timings.prepare+=began.elapsed();
        self.enqueue(Entry{field,meta,prepared,past_similarity:[None,None]});
        if self.pending.len()>(if self.config.extreme(){4}else{0}) {Ok(self.pop_ready())}else{Ok(None)}
    }
    fn prepare_one(work:&mut pal::Workspace,(field,meta):(Field,FieldMeta),g:&Geometry,s:&Settings)->Entry {
        let c=field.chroma().expect("chroma validated by push");
        let p=dsp::with_fft_gaussian(true,||pal::prepare_reusing(work,field.luma(),c,&meta,g,s.notch as Sample,s.spatial as Sample,s.preset==Preset::PalExtremeDetail));
        Entry{field,meta,prepared:Prepared::Extreme(p),past_similarity:[None,None]}
    }
    fn enqueue(&mut self,entry:Entry){
        if let Prepared::Extreme(p)=&entry.prepared {
            self.timings.prepared_count+=1;
            for (sum,seconds) in self.timings.stages.iter_mut().zip(p.stage_seconds){*sum+=seconds;}
        }
        self.pending.push_back(entry);
    }
    pub fn pop(&mut self)->Option<Field> {
        if let Some(last)=self.staged.take(){
            let began=Instant::now();
            let entry=Self::prepare_one(&mut self.workspace,last,&self.config.geometry,&self.config.settings);
            self.timings.prepare+=began.elapsed();
            self.enqueue(entry);
        }
        self.pop_ready()
    }
    fn pop_ready(&mut self)->Option<Field> {
        let Entry{mut field,meta,prepared,mut past_similarity}=self.pending.pop_front()?;
        let loc=field.inner.info.file_loc;
        let g=&self.config.geometry;let s=&self.config.settings;
        let began=Instant::now();
        let mut out=match &prepared {
            Prepared::Bypass=>field.luma().to_vec(),
            Prepared::Single(y)=>y.clone(),
            Prepared::Extreme(p)=>{
                let mut refs=Vec::new();
                // Preserve the standalone +/-2 and +/-4 same-parity rule.
                // Additionally reject discontinuous RF positions at seek/segment boundaries.
                let matches=|other:&FieldMeta,other_loc:u64,d:usize| {
                    let expected=self.config.spf.saturating_mul(d as u64);
                    other.is_first_field==meta.is_first_field&&!other.is_duplicate_field&&!meta.is_duplicate_field
                    && loc.abs_diff(other_loc).abs_diff(expected)<=self.config.spf/3
                };
                // Reuse the symmetric weights when the later field reaches
                // the front. Histories and offsets retain the original order.
                for (i,h) in self.history.iter().enumerate() {
                    let d=self.history.len()-i;
                    if (d==2||d==4)&&matches(&h.meta,h.loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            // A caller can pop before all future fields have
                            // arrived; in that case calculate the missing pair.
                            past_similarity[d/2-1].get_or_insert_with(||pal::pair_similarity(p,n,d,g));
                        }
                    }
                }
                for (i,h) in self.pending.iter_mut().enumerate() {
                    let d=i+1;
                    if (d==2||d==4)&&matches(&h.meta,h.field.inner.info.file_loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            h.past_similarity[d/2-1]=Some(pal::pair_similarity(p,n,d,g));
                        }
                    }
                }
                for (i,h) in self.history.iter().enumerate() {
                    let d=self.history.len()-i;
                    if (d==2||d==4)&&matches(&h.meta,h.loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            refs.push((n,d,past_similarity[d/2-1].as_deref().expect("matching past pair")));
                        }
                    }
                }
                for (i,h) in self.pending.iter().enumerate() {
                    let d=i+1;
                    if (d==2||d==4)&&matches(&h.meta,h.field.inner.info.file_loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            refs.push((n,d,h.past_similarity[d/2-1].as_deref().expect("matching future pair")));
                        }
                    }
                }
                dsp::with_fft_gaussian(true,||pal::finish_cached_with_strength(p,&refs,g,s.temporal as Sample))
            }
        };
        if s.preset!=Preset::Off && s.mix!=1.0 {
            for (v,&y) in out.iter_mut().zip(field.luma()) {*v=dsp::u16_round(y as f64+(*v as f64-y as f64)*s.mix);}
        }
        self.timings.finish+=began.elapsed();
        // Same order as the standalone workflow: crosshatch then edge-local
        // luma deringing. Chroma alignment is independent and runs last,
        // so it never changes the chroma confidence used by crosshatch.
        if self.config.deringing.active(){
            let began=Instant::now();
            out=deringing::correct(&out,&meta,g,self.config.deringing);
            self.timings.deringing+=began.elapsed();
        }
        if s.preset!=Preset::Off || self.config.deringing.active(){
            field.set_corrected_luma(out);
        }
        if self.config.chroma.active(){
            // The input was validated in push(); it remains unchanged until now.
            if let Some(c)=field.chroma(){
                let began=Instant::now();
                let corrected=chroma_adjust::correct(c,&meta,g,self.config.chroma);
                self.timings.chroma+=began.elapsed();
                field.set_corrected_chroma(corrected);
            }
        }
        if self.config.extreme(){
            self.history.push_back(History{loc,meta,prepared});
            if self.history.len()>4 {
                if let Some(History{prepared:Prepared::Extreme(p),..})=self.history.pop_front(){
                    if self.paired && self.workspace.retired.is_some(){self.second.retired=Some(p);}
                    else{self.workspace.retired=Some(p);}
                }
            }
        }
        self.timings.fields+=1;
        if self.timings.fields%500==0{self.log_timings();}
        Some(field)
    }
}
