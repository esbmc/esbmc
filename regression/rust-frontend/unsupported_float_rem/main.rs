fn main() {
    let x = esbmc::any_f32();
    let y = x % 2.0;
    assert!(y < 2.0);
}
