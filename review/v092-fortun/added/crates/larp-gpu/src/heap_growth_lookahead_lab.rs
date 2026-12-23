//! Test-only counterfactual admission lab. Time is 0.1 ms, no sleep, device,
//! driver calls or production flags. All service times are assumptions: the
//! observed overlapping wall durations are NOT isolated driver service times.
//! A decision only sees pressure, completed growth history and past samples.
//! In particular, it never reads the future texture or Upload arrival list.

const RETRY: u64 = 1000; // real V2.8 NoFit cooldown (100ms)
const END: u64 = 12_000;

#[derive(Clone, Copy, Debug)]
enum Policy {
    Cross,
    // Unconditional delay from initial opportunity. This is a hypothetical
    // timer policy, not implementable by shortening the existing NoFit retry.
    FixedHold(u64),
    // Recent *completed* texture growth, not future growth.
    Recent(u64),
    // Only one predictive rejection; actual active pressure still wins.
    BoundedRecent(u64),
    // Require corroboration by fresh, already-observed pressure samples.
    Corroborated(u64),
}

#[derive(Clone, Copy, Default)]
struct PastSample {
    age: u64,
    requests_20ms: u32,
    aligned_gap_small: bool,
    concurrent: u32,
}

#[derive(Clone, Copy)]
struct Texture {
    arrival: u64,
    service: u64,
    publish: u64,
}

struct Case {
    name: &'static str,
    // Completion of a preceding driver call, before t=0. None = unknown.
    prior_age: Option<u64>,
    // Hypothetical recent pool sample; not an oracle and not present in the
    // V32 trace. A real sample needs class/alignment and freshness metadata.
    sample: Option<PastSample>,
    textures: Vec<Texture>,
    upload_demand: Option<u64>,
    upload_service: u64,
    // New demand that could request a standby again after rejection. A
    // post-ready speculative precreate does NOT guarantee another request.
    retries: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Job {
    admitted: Option<u64>,
    start: Option<u64>,
    end: Option<u64>,
    ready: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct ResultRow {
    texture_max: u64,
    texture_sum: u64,
    upload_latency: Option<u64>,
    upload_wait_for_piece: Option<u64>,
    optional_ready: Option<u64>,
    mandatory_creates: u64,
    optional_creates: u64,
    joined: u64,
    ready_hit: u64,
    active_rejects: u64,
    predictive_rejects: u64,
    overlap: u64,
}

// Separate pure admission function: no future workload state is passed.
fn predict_defer(policy: Policy, now: u64, last_growth: Option<i64>,
    sample: Option<PastSample>, already_rejected: bool) -> bool {
    let recent = |window:u64| last_growth.is_some_and(|t|
        (now as i64).saturating_sub(t) < window as i64);
    match policy {
        Policy::Cross => false,
        Policy::FixedHold(window) => now < window,
        Policy::Recent(window) => recent(window),
        Policy::BoundedRecent(window) => !already_rejected && recent(window),
        Policy::Corroborated(window) => {
            let Some(s)=sample else {return false;};
            // These are synthetic thresholds, not proposed production
            // tuning. A stale/unknown sample never authorizes prediction.
            !already_rejected && recent(window) && s.age.saturating_add(now)<=200
                && s.requests_20ms>=8 && s.aligned_gap_small && s.concurrent>=2
        }
    }
}

fn simulate(case:&Case, policy:Policy, serial:bool) -> ResultRow {
    let mut row=ResultRow::default();
    let mut texture=vec![Job::default();case.textures.len()];
    let mut upload=Job::default();
    let mut optional=false;
    let mut next_attempt=Some(0);
    let mut last_growth=case.prior_age.map(|age|-(age as i64));
    for now in 0..=END {
        // A completed texture driver call releases real cross-growth
        // pressure even if its resource is not yet usable.
        for t in &texture {
            if t.end==Some(now) {last_growth=Some(now as i64);}
        }
        for (r,t) in case.textures.iter().zip(&mut texture) {
            if r.arrival==now {t.admitted=Some(now);}
        }
        let pressure=texture.iter().any(|t|
            t.admitted.is_some() && t.end.is_none_or(|end|end>now));
        // Mandatory Upload never waits for a predictive timer. It either
        // consumes a published heap, joins an admitted optional creation
        // (V32 gate), or starts its own driver request immediately.
        if case.upload_demand==Some(now) {
            next_attempt=None;
            if optional {
                if upload.ready.is_some_and(|t|t<=now) {row.ready_hit+=1;}
                else {row.joined+=1;}
            } else {
                assert!(upload.admitted.is_none());
                upload.admitted=Some(now);
                row.mandatory_creates+=1;
            }
        }
        if next_attempt==Some(now) && upload.admitted.is_none() {
            if pressure {
                row.active_rejects+=1;
                next_attempt=case.retries.then_some(now+RETRY);
            } else if predict_defer(policy,now,last_growth,case.sample,row.predictive_rejects!=0) {
                row.predictive_rejects+=1;
                // FixedHold is a separate hypothetical timer. All real
                // reject-based variants use 100ms and need another demand.
                next_attempt=match policy {
                    Policy::FixedHold(window) => Some(window),
                    _ => case.retries.then_some(now+RETRY),
                };
            } else {
                upload.admitted=Some(now);
                optional=true;
                row.optional_creates+=1;
                next_attempt=None;
            }
        }

        // Driver hypothesis A: independent calls. Hypothesis B: a
        // nonpreemptive FIFO bottleneck internal to the driver. This is
        // NOT a new application lock and neither hypothesis is inferred
        // from the observed overlap. Ties favor mandatory texture.
        let busy=texture.iter().chain(std::iter::once(&upload))
            .any(|t|t.end.is_some_and(|e|e>now));
        let mut admitted:Vec<(u64,usize)>=texture.iter().enumerate()
            .filter_map(|(i,t)|if t.start.is_none() {t.admitted.map(|a|(a,i))} else {None})
            .collect();
        let upload_index=texture.len();
        if upload.start.is_none() {
            if let Some(a)=upload.admitted {admitted.push((a,upload_index));}
        }
        admitted.sort_unstable();
        if !serial || !busy {
            let limit=if serial {1} else {admitted.len()};
            for (_,i) in admitted.into_iter().take(limit) {
                let (t,service,publish)=if i==upload_index {
                    (&mut upload,case.upload_service,30) // heap publication
                } else {
                    (&mut texture[i],case.textures[i].service,case.textures[i].publish)
                };
                t.start=Some(now);
                t.end=Some(now+service);
                t.ready=Some(now+service+publish);
            }
        }
        if texture.iter().all(|t|t.ready.is_some_and(|r|r<=now)) &&
            (upload.ready.is_some_and(|r|r<=now) ||
                (next_attempt.is_none() && case.upload_demand.is_none() && upload.admitted.is_none()))
            && case.upload_demand.is_none_or(|a|a<=now)
        {break;}
    }
    for (r,t) in case.textures.iter().zip(&texture) {
        let delay=t.ready.expect("texture finished")-r.arrival;
        row.texture_max=row.texture_max.max(delay);
        row.texture_sum+=delay;
        if optional {
            let overlap_start=t.start.unwrap().max(upload.start.unwrap());
            let overlap_end=t.end.unwrap().min(upload.end.unwrap());
            row.overlap+=overlap_end.saturating_sub(overlap_start);
        }
    }
    if let Some(a)=case.upload_demand {
        let ready=upload.ready.expect("mandatory Upload finished");
        let wait=ready.saturating_sub(a);
        row.upload_wait_for_piece=Some(wait);
        row.upload_latency=Some(wait+20); // placement/map cost after piece
    }
    if optional {row.optional_ready=upload.ready;}
    row
}

fn cases()->Vec<Case> {
    let tex=|arrival,service|Texture{arrival,service,publish:2};
    let corroboration=Some(PastSample{age:10,requests_20ms:16,aligned_gap_small:true,concurrent:2});
    vec![
        // Observed frame3883 ordering rounded to 0.1ms, with unknown
        // isolated service durations. Model publication/map costs separately.
        Case{name:"first_no_known_prior",prior_age:None,sample:None,
            textures:vec![tex(476,544)],upload_demand:Some(637),upload_service:1001,retries:true},
        Case{name:"second_recent_growth",prior_age:Some(249),sample:None,
            textures:vec![tex(176,784)],upload_demand:Some(274),upload_service:940,retries:true},
        Case{name:"second_hypothetical_corroboration",prior_age:Some(249),sample:corroboration,
            textures:vec![tex(176,784)],upload_demand:Some(274),upload_service:940,retries:true},
        Case{name:"false_positive_no_texture_early_upload",prior_age:Some(10),sample:corroboration,
            textures:vec![],upload_demand:Some(300),upload_service:940,retries:true},
        Case{name:"false_positive_no_texture_late_upload",prior_age:Some(10),sample:corroboration,
            textures:vec![],upload_demand:Some(2200),upload_service:940,retries:true},
        Case{name:"false_positive_no_future_demand",prior_age:Some(10),sample:corroboration,
            textures:vec![],upload_demand:None,upload_service:940,retries:false},
        Case{name:"real_pressure_then_slack",prior_age:Some(10),sample:corroboration,
            textures:vec![tex(176,784)],upload_demand:Some(2400),upload_service:940,retries:true},
        Case{name:"ongoing_pressure_urgent_upload",prior_age:Some(10),sample:corroboration,
            textures:(0..8).map(|i|tex(i*500,700)).collect(),upload_demand:Some(1200),upload_service:940,retries:true},
        Case{name:"ongoing_pressure_no_upload",prior_age:Some(10),sample:corroboration,
            textures:(0..8).map(|i|tex(i*500,700)).collect(),upload_demand:None,upload_service:940,retries:true},
        Case{name:"stale_signal",prior_age:Some(2000),sample:Some(PastSample{age:300,..corroboration.unwrap()}),
            textures:vec![tex(176,784)],upload_demand:Some(274),upload_service:940,retries:true},
    ]
}

#[test]
fn v33_lookahead_no_oracle_policy_matrix() {
    let policies=[Policy::Cross,Policy::FixedHold(250),Policy::FixedHold(500),
        Policy::FixedHold(1000),Policy::Recent(250),Policy::Recent(500),Policy::Recent(1000),
        Policy::BoundedRecent(500),Policy::Corroborated(500)];
    for policy in policies {
        let mut extra_mandatory=0;
        let mut upload_regressions=0;
        let mut texture_improvements=0;
        let mut texture_regressions=0;
        let mut optional_not_ready=0;
        for case in cases() {
            for serial in [false,true] {
                let baseline=simulate(&case,Policy::Cross,serial);
                let r=simulate(&case,policy,serial);
                extra_mandatory+=r.mandatory_creates.saturating_sub(baseline.mandatory_creates);
                upload_regressions+=u64::from(r.upload_latency>baseline.upload_latency);
                texture_improvements+=u64::from(r.texture_max<baseline.texture_max);
                texture_regressions+=u64::from(r.texture_max>baseline.texture_max);
                optional_not_ready+=u64::from(r.optional_ready.is_none());
                println!("lookahead case={} policy={policy:?} serial_driver={serial} tick_us=100 texture_max={} texture_sum={} upload_to_usable={:?} upload_wait_piece={:?} optional_ready={:?} mandatory_creates={} optional_creates={} joined={} ready_hit={} active_rejects={} predictive_rejects={} pairwise_overlap={}",
                    case.name,r.texture_max,r.texture_sum,r.upload_latency,r.upload_wait_for_piece,
                    r.optional_ready,r.mandatory_creates,r.optional_creates,r.joined,r.ready_hit,
                    r.active_rejects,r.predictive_rejects,r.overlap);
                if !serial {
                    assert_eq!(r.texture_max,baseline.texture_max,
                        "independent driver cannot gain texture service time by deferral");
                }
                assert!(r.mandatory_creates<=1 && r.optional_creates<=1);
                if case.upload_demand.is_some() {
                    assert_eq!(r.mandatory_creates+r.optional_creates,1);
                }
            }
        }
        println!("lookahead_summary policy={policy:?} extra_mandatory={extra_mandatory} upload_regressions={upload_regressions} texture_improvements={texture_improvements} texture_regressions={texture_regressions} optional_not_ready={optional_not_ready}");
        if !matches!(policy,Policy::Cross) {
            // A single counterexample disqualifies a general no-regression
            // runtime claim; don't average it away with a texture win.
            assert!(extra_mandatory>0,"matrix must include mandatory fallback risk");
        }
    }
}

#[test]
fn v33_lookahead_no_prior_and_second_optional_fallback() {
    let c=cases();
    for serial in [false,true] {
        let first=simulate(&c[0],Policy::Cross,serial);
        let recent=simulate(&c[0],Policy::Recent(500),serial);
        assert_eq!(first.upload_latency,recent.upload_latency);
        assert_eq!(first.texture_max,recent.texture_max);
        assert_eq!(recent.predictive_rejects,0);
        let second=simulate(&c[1],Policy::Cross,serial);
        let deferred=simulate(&c[1],Policy::Recent(500),serial);
        assert_eq!(second.joined,1);
        assert_eq!(second.overlap, if serial { 0 } else { 764 });
        assert_eq!(deferred.mandatory_creates,1);
        assert!(deferred.upload_latency>second.upload_latency);
    }
}
