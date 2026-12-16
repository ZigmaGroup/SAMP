//! Micro-benchmark: variable-base multi-scalar multiplication in BLS12-381 G1.
//!
//! Measures `G1Projective::msm` (arkworks 0.5, Pippenger with signed digits)
//! over `d` independent random affine bases. Two scalar distributions:
//!
//! * `full`: uniform scalars in F_r (255-bit); the generic worst case.
//! * `aggregate`: signed integers |x| <= clients * (2^(bits-1) - 1), the range
//!   of an aggregate of `clients` b-bit quantized updates. The verifier moves
//!   each sign onto the base (g^x = (g^-1)^|x|); that negation is timed.
//!
//! Output: one JSON object on stdout. Thread count follows RAYON_NUM_THREADS.

use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use ark_bls12_381::{Fr, G1Affine, G1Projective};
use ark_ec::{CurveGroup, VariableBaseMSM};
use ark_ff::{PrimeField, UniformRand};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

const DEFAULT_D: usize = 472_756;
const CHUNK: usize = 4096;

struct Args {
    d: usize,
    reps: usize,
    warmup: usize,
    scalars: String,
    bits: u32,
    clients: u64,
    seed: u64,
}

fn parse_args() -> Args {
    let mut args = Args {
        d: DEFAULT_D,
        reps: 20,
        warmup: 3,
        scalars: "full".into(),
        bits: 16,
        clients: 8,
        seed: 20261209,
    };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        let value = raw.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", raw[i]));
        match raw[i].as_str() {
            "--d" => args.d = value.parse().expect("--d"),
            "--reps" => args.reps = value.parse().expect("--reps"),
            "--warmup" => args.warmup = value.parse().expect("--warmup"),
            "--scalars" => args.scalars = value.clone(),
            "--bits" => args.bits = value.parse().expect("--bits"),
            "--clients" => args.clients = value.parse().expect("--clients"),
            "--seed" => args.seed = value.parse().expect("--seed"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    assert!(args.d > 0 && args.reps >= 2, "need d > 0 and reps >= 2");
    assert!(
        args.scalars == "full" || args.scalars == "aggregate",
        "--scalars must be full or aggregate"
    );
    assert!((2..=32).contains(&args.bits) && args.clients >= 1);
    args
}

fn chunk_rng(seed: u64, stream: u64, chunk: usize) -> ChaCha20Rng {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    rng.set_stream(stream);
    rng.set_word_pos((chunk as u128) << 40);
    rng
}

/// Independent uniformly random bases (random multiples of the generator).
fn random_bases(d: usize, seed: u64) -> Vec<G1Affine> {
    let projective: Vec<G1Projective> = (0..d.div_ceil(CHUNK))
        .into_par_iter()
        .flat_map_iter(|chunk| {
            let mut rng = chunk_rng(seed, 1, chunk);
            let len = CHUNK.min(d - chunk * CHUNK);
            (0..len).map(move |_| G1Projective::rand(&mut rng)).collect::<Vec<_>>()
        })
        .collect();
    G1Projective::normalize_batch(&projective)
}

fn full_scalars(d: usize, seed: u64) -> Vec<Fr> {
    (0..d.div_ceil(CHUNK))
        .into_par_iter()
        .flat_map_iter(|chunk| {
            let mut rng = chunk_rng(seed, 2, chunk);
            let len = CHUNK.min(d - chunk * CHUNK);
            (0..len).map(move |_| Fr::rand(&mut rng)).collect::<Vec<_>>()
        })
        .collect()
}

/// Signed aggregate coordinates in [-bound, bound].
fn aggregate_values(d: usize, seed: u64, bound: u64) -> Vec<i64> {
    let span = 2 * bound + 1;
    (0..d.div_ceil(CHUNK))
        .into_par_iter()
        .flat_map_iter(|chunk| {
            let mut rng = chunk_rng(seed, 3, chunk);
            let len = CHUNK.min(d - chunk * CHUNK);
            (0..len)
                .map(move |_| (rng.next_u64() % span) as i64 - bound as i64)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn field_of(value: i64) -> Fr {
    if value < 0 {
        -Fr::from(value.unsigned_abs())
    } else {
        Fr::from(value as u64)
    }
}

/// Verifier-side evaluation of prod g_l^{x_l} for signed small x_l.
fn msm_signed(bases: &[G1Affine], values: &[i64]) -> G1Projective {
    let (signed_bases, magnitudes): (Vec<G1Affine>, Vec<<Fr as PrimeField>::BigInt>) = bases
        .par_iter()
        .zip(values.par_iter())
        .map(|(base, &value)| {
            let base = if value < 0 { -*base } else { *base };
            (base, Fr::from(value.unsigned_abs()).into_bigint())
        })
        .unzip();
    G1Projective::msm_bigint(&signed_bases, &magnitudes)
}

fn naive(bases: &[G1Affine], scalars: &[Fr]) -> G1Projective {
    bases.iter().zip(scalars).map(|(base, scalar)| *base * scalar).sum()
}

fn cpu_model() -> String {
    if let Ok(output) = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output() {
        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !text.is_empty() {
            return text;
        }
    }
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split(':').nth(1))
                .map(|name| name.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into())
}

fn json_list(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:.6}")).collect();
    format!("[{}]", items.join(", "))
}

fn main() {
    let args = parse_args();
    let threads = rayon::current_num_threads();
    let bound = args.clients * ((1u64 << (args.bits - 1)) - 1);

    let setup = Instant::now();
    let bases = random_bases(args.d, args.seed);
    let (scalars, values) = if args.scalars == "full" {
        (full_scalars(args.d, args.seed), Vec::new())
    } else {
        let values = aggregate_values(args.d, args.seed, bound);
        (values.iter().map(|&v| field_of(v)).collect(), values)
    };
    let setup_seconds = setup.elapsed().as_secs_f64();

    let run = |bases: &[G1Affine], scalars: &[Fr], values: &[i64]| -> G1Projective {
        if values.is_empty() {
            G1Projective::msm(bases, scalars).expect("equal lengths")
        } else {
            msm_signed(bases, values)
        }
    };

    // Correctness: the measured routine against naive scalar multiplication.
    let check = args.d.min(1024);
    let small_values = if values.is_empty() { &values[..] } else { &values[..check] };
    assert_eq!(
        run(&bases[..check], &scalars[..check], small_values),
        naive(&bases[..check], &scalars[..check]),
        "MSM disagrees with naive evaluation"
    );
    // Full-length agreement between the signed path and the generic MSM.
    let reference = G1Projective::msm(&bases, &scalars).expect("equal lengths");
    assert_eq!(run(&bases, &scalars, &values), reference, "full-length mismatch");

    for _ in 0..args.warmup {
        let _ = black_box(run(black_box(&bases), black_box(&scalars), black_box(&values)));
    }
    let mut seconds = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let started = Instant::now();
        let result = run(black_box(&bases), black_box(&scalars), black_box(&values));
        seconds.push(started.elapsed().as_secs_f64());
        assert_eq!(black_box(result), reference);
    }

    let n = seconds.len() as f64;
    let mean = seconds.iter().sum::<f64>() / n;
    let std = (seconds.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let mut sorted = seconds.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    };

    let scalar_note = if args.scalars == "full" {
        "uniform F_r (255-bit)".to_string()
    } else {
        format!(
            "signed |x| <= {} * (2^{} - 1) = {}; sign moved to base, negation timed",
            args.clients,
            args.bits - 1,
            bound
        )
    };
    println!("{{");
    println!("  \"benchmark\": \"BLS12-381 G1 variable-base MSM\",");
    println!("  \"library\": \"arkworks ark-ec 0.5.0 / ark-bls12-381 0.5.0 (parallel, asm)\",");
    println!("  \"algorithm\": \"Pippenger, signed digits (msm_bigint_wnaf)\",");
    println!("  \"d\": {},", args.d);
    println!("  \"scalars\": \"{}\",", args.scalars);
    println!("  \"scalar_distribution\": \"{scalar_note}\",");
    println!("  \"cpu_model\": \"{}\",", cpu_model());
    println!("  \"os\": \"{} {}\",", std::env::consts::OS, std::env::consts::ARCH);
    println!("  \"rayon_threads\": {threads},");
    println!("  \"seed\": {},", args.seed);
    println!("  \"setup_seconds\": {setup_seconds:.3},");
    println!("  \"warmup\": {},", args.warmup);
    println!("  \"reps\": {},", args.reps);
    println!("  \"mean_seconds\": {mean:.6},");
    println!("  \"std_seconds\": {std:.6},");
    println!("  \"min_seconds\": {:.6},", sorted[0]);
    println!("  \"median_seconds\": {median:.6},");
    println!("  \"max_seconds\": {:.6},", sorted[sorted.len() - 1]);
    println!("  \"correctness\": \"msm == naive on first {check}; all runs == reference\",");
    println!("  \"run_seconds\": {}", json_list(&seconds));
    println!("}}");
    eprintln!(
        "d={} scalars={} threads={}: {:.3} ± {:.3} s (mean ± sample std, n={})",
        args.d, args.scalars, threads, mean, std, args.reps
    );
}
