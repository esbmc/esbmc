fn main() {
    let a = [1u8, 2, 3];
    let b = [4u8, 5];
    let c = esbmc::any_bool();
    let s: &[u8] = if c { &a } else { &b };
    assert!(s.len() < 3);
}
