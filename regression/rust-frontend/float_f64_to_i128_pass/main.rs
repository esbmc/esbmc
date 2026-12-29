fn main() {
    let y = esbmc::any_f64();
    esbmc::assume(y > -1.0e30 && y < 1.0e30);
    let t = y as i128;
    if y >= 0.0 {
        assert!(t >= 0 && (t as f64) <= y);
    }
}
