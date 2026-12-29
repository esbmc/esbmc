// Checks the bounds of `exp_enclosure`, `log_enclosure` and the powf rule in
// rust_mir.cpp against the platform's libm: every f32 (or every STRIDE-th) and
// random f64s, with their boundary values. The formulas and constants are
// those of the C++ side.
//
//   rustc --edition=2021 -O float_bounds.rs && ./float_bounds [STRIDE] [F64_RUNS]
macro_rules! bounds {
    ($name:ident, $f:ty, $bits:ty, $int:ty, $mantissa:expr, $bias:expr) => {
        mod $name {
            const UNIT: i32 = 1 << 16;
            const SLACK: i32 = UNIT / 1024;
            fn power_of_two(e: $int) -> $f {
                <$f>::from_bits(((e + $bias) as $bits) << $mantissa)
            }
            fn line(x: i32, intercept: f64, slope: i32) -> i32 {
                (intercept * UNIT as f64).round() as i32 + (x * slope >> 10)
            }
            fn exp(x: $f, log2_base: f64) -> ($f, $f) {
                let from_fixed =
                    |n: i32| <$f>::from_bits(((n + $bias * UNIT) as $bits) << ($mantissa - 16));
                let exponent = x * (log2_base * UNIT as f64) as $f;
                if exponent >= (($bias + 1) * UNIT) as $f {
                    return (power_of_two($bias), <$f>::INFINITY);
                }
                if exponent < ((1 - $bias) * UNIT) as $f {
                    return (0.0, power_of_two(2 - $bias));
                }
                let n = exponent as i32;
                let f = n & (UNIT - 1);
                let below = line(f, 0.0, 704)
                    .max(line(f, -0.0861, 1024))
                    .max(line(f, -0.2601, 1280))
                    - SLACK;
                let low = n - f + if below < 0 { 2 * below } else { below };
                let high = n - f + SLACK + line(f, 0.0, 852).max(line(f, -0.1716, 1200));
                let high = if high >= ($bias + 1) * UNIT {
                    <$f>::INFINITY
                } else {
                    from_fixed(high)
                };
                (from_fixed(low), high)
            }
            fn log(x: $f, log_2: f64) -> ($f, $f) {
                let biased = (x.to_bits() >> ($mantissa - 16)) as i32;
                let g = biased & (UNIT - 1);
                let e = biased - g - $bias * UNIT;
                let below = line(g, 0.0, 1197).min(line(g, 0.1708, 848));
                let above = line(g, 0.00165, 1408)
                    .min(line(g, 0.0861, 1024))
                    .min(line(g, 0.2512, 768));
                let (low, high) = if biased < UNIT {
                    ((1 - $bias - $mantissa) * UNIT, (1 - $bias) * UNIT)
                } else {
                    (e + below, e + above)
                };
                let scale = (log_2 / UNIT as f64) as $f;
                ((low - SLACK) as $f * scale, (high + SLACK) as $f * scale)
            }
            fn check(
                name: &str,
                x: $f,
                r: $f,
                special: Option<$f>,
                (low, high): ($f, $f),
                above: bool,
                pivot: $f,
            ) {
                let ok = match special {
                    Some(v) => v == r || (v.is_nan() && r.is_nan()),
                    None => low <= r && r <= high && if above { r >= pivot } else { r <= pivot },
                };
                let ok = ok && (!name.starts_with("exp") || r.is_nan() || r.is_sign_positive());
                assert!(
                    ok,
                    "{name}({x:e}) = {r:e} is not in [{low:e}, {high:e}] or {special:?}"
                );
            }
            pub fn unary(x: $f) {
                use std::hint::black_box as b;
                let special = if x.is_nan() {
                    Some(x)
                } else if x == 0.0 {
                    Some(1.0)
                } else if x.is_infinite() {
                    Some(if x > 0.0 { x } else { 0.0 })
                } else {
                    None
                };
                let e = std::f64::consts::LOG2_E;
                check("exp", x, b(x).exp(), special, exp(x, e), x > 0.0, 1.0);
                check("exp2", x, b(x).exp2(), special, exp(x, 1.0), x > 0.0, 1.0);
                let special = if x.is_nan() || x < 0.0 {
                    Some(<$f>::NAN)
                } else if x == 0.0 {
                    Some(-<$f>::INFINITY)
                } else if x.is_infinite() {
                    Some(x)
                } else if x == 1.0 {
                    Some(0.0)
                } else {
                    None
                };
                use std::f64::consts::{LN_2, LOG10_2};
                check("ln", x, b(x).ln(), special, log(x, LN_2), x > 1.0, 0.0);
                check("log2", x, b(x).log2(), special, log(x, 1.0), x > 1.0, 0.0);
                check(
                    "log10",
                    x,
                    b(x).log10(),
                    special,
                    log(x, LOG10_2),
                    x > 1.0,
                    0.0,
                );
            }
            pub fn powf(x: $f, y: $f) {
                let r = std::hint::black_box(x).powf(y);
                let one = y == 0.0 || x == 1.0;
                let ok = if x.is_nan() || y.is_nan() {
                    r.is_nan() || one && r == 1.0
                } else if one {
                    r == 1.0
                } else if x.is_sign_negative() {
                    true
                } else {
                    r.is_sign_positive()
                        && if (x > 1.0) == (y > 0.0) {
                            r >= 1.0
                        } else {
                            r <= 1.0
                        }
                };
                assert!(ok, "powf({x:e}, {y:e}) = {r:e}");
            }
            pub fn boundary() -> Vec<$f> {
                let tiny = <$f>::from_bits(1);
                let max = <$f>::MAX;
                let mut v = vec![0.0, tiny, <$f>::MIN_POSITIVE, 0.5, 1.0, 2.0, 10.0, max];
                v.extend((-$bias - $mantissa - 3..$bias + 3).map(|i| i as $f));
                v.extend((1 - $bias..=$bias).map(power_of_two));
                v.extend([<$f>::INFINITY, <$f>::NAN]);
                let near: Vec<$f> = v
                    .iter()
                    .flat_map(|x| [x.next_down(), *x, x.next_up()])
                    .collect();
                near.iter().flat_map(|x| [*x, -*x]).collect()
            }
        }
    };
}
bounds!(single, f32, u32, i32, 23, 127);
bounds!(double, f64, u64, i64, 52, 1023);

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn main() {
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let stride = *args.first().unwrap_or(&1);
    let runs = *args.get(1).unwrap_or(&100_000_000);
    single::boundary().into_iter().for_each(single::unary);
    double::boundary().into_iter().for_each(double::unary);
    let few: Vec<f64> = double::boundary().into_iter().step_by(7).collect();
    for &x in &few {
        for &y in &few {
            double::powf(x, y);
            single::powf(x as f32, y as f32);
        }
    }
    std::thread::scope(|s| {
        for thread in 0..4u64 {
            s.spawn(move || {
                let mut x = thread * stride;
                while x < 1 << 32 {
                    single::unary(f32::from_bits(x as u32));
                    x += 4 * stride;
                }
                let mut state = thread;
                for _ in 0..runs / 4 {
                    let (a, b) = (next(&mut state), next(&mut state));
                    // Any bit pattern, then a value of ordinary size.
                    double::unary(f64::from_bits(a));
                    double::unary((a as i64 as f64) / (1u64 << (b % 64)) as f64);
                    double::powf(f64::from_bits(a), f64::from_bits(b));
                    double::powf(
                        (a >> 40) as f64 / 65536.0,
                        (b as i64 >> 40) as f64 / 65536.0,
                    );
                    single::powf(f32::from_bits(a as u32), f32::from_bits(b as u32));
                }
            });
        }
    });
    println!("ok: every {stride} of 2^32 f32, {runs} random f64");
}
