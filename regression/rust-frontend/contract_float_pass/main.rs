fn clamp(x: f32) -> f32 {
    esbmc::requires(|| x >= 0.0);
    esbmc::ensures(|r: &f32| *r <= 1.0 && *r + 1.0 >= 1.0);
    if x > 1.0 { 1.0 } else { x }
}

fn main() {
    clamp(esbmc::any_f32());
}
