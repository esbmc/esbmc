//! Test-only stand-in for `src/rust-frontend/runtime.rs` that runs a fixture
//! natively. It is never linked into ESBMC.
//!
//! `ESBMC_ORACLE_INPUTS` holds comma-separated values consumed by the
//! `any_*` calls in order (`0`/`1` for `bool`). Once they run out, values
//! come from a generator seeded by `ESBMC_ORACLE_SEED` if it is set;
//! otherwise the process prints `esbmc-oracle: need <type>` and exits with
//! status 3 so the caller can extend the list. Every value handed out is
//! printed as `esbmc-oracle: <type> <value>`. `assume(false)` marks an
//! infeasible path and exits with status 0.
#![forbid(unsafe_code)]

use std::sync::Mutex;

struct Inputs {
    values: Vec<String>,
    next: usize,
    seed: Option<u64>,
}

static INPUTS: Mutex<Option<Inputs>> = Mutex::new(None);

fn load() -> Inputs {
    let values = std::env::var("ESBMC_ORACLE_INPUTS")
        .unwrap_or_default()
        .split(',')
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .collect();
    let seed = std::env::var("ESBMC_ORACLE_SEED")
        .ok()
        .map(|s| s.parse().expect("ESBMC_ORACLE_SEED must be a u64"));
    Inputs {
        values,
        next: 0,
        seed,
    }
}

// splitmix64
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The next listed input, or `Err` with random bits for the caller to
/// truncate.
fn next(ty: &str) -> Result<i128, u64> {
    let mut guard = INPUTS.lock().unwrap();
    let inputs = guard.get_or_insert_with(load);
    let value = if let Some(text) = inputs.values.get(inputs.next) {
        Ok(match text.as_str() {
            "true" => 1,
            "false" => 0,
            _ => text
                .parse()
                .unwrap_or_else(|_| panic!("esbmc-oracle: bad input {text:?} for {ty}")),
        })
    } else if let Some(seed) = inputs.seed.as_mut() {
        // Log-uniform magnitude so that small values, which `assume`s tend to
        // select, are drawn as often as large ones; the sign bit is random.
        let width = random(seed) % 64 + 1;
        let magnitude = random(seed) >> (64 - width);
        Err(if random(seed) & 1 == 1 {
            magnitude.wrapping_neg()
        } else {
            magnitude
        })
    } else {
        eprintln!("esbmc-oracle: need {ty}");
        std::process::exit(3);
    };
    inputs.next += 1;
    value
}

macro_rules! any {
    ($($name:ident: $t:ty),*) => {$(
        pub fn $name() -> $t {
            let ty = stringify!($t);
            let v = match next(ty) {
                Ok(raw) => <$t>::try_from(raw)
                    .unwrap_or_else(|_| panic!("esbmc-oracle: {raw} does not fit {ty}")),
                Err(bits) => bits as $t,
            };
            eprintln!("esbmc-oracle: {ty} {v}");
            v
        }
    )*};
}

any!(any_u8: u8, any_u16: u16, any_u32: u32, any_u64: u64, any_usize: usize,
     any_i8: i8, any_i16: i16, any_i32: i32, any_i64: i64, any_isize: isize);

pub fn any_bool() -> bool {
    let v = match next("bool") {
        Ok(0) => false,
        Ok(1) => true,
        Ok(raw) => panic!("esbmc-oracle: {raw} is not a bool"),
        Err(bits) => bits & 1 == 1,
    };
    eprintln!("esbmc-oracle: bool {v}");
    v
}

pub fn assume(condition: bool) {
    if !condition {
        eprintln!("esbmc-oracle: infeasible");
        std::process::exit(0);
    }
}
