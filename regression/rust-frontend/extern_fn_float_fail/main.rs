extern "C" {
    fn gain(x: f64) -> f64;
}

fn main() {
    let g = unsafe { gain(1.0) };
    assert!(g == g);
}
