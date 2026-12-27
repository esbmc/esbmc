fn main() {
    let b = esbmc::any_bool();
    let s = format!("{:?}", [b]);
    assert!(s.len() == if b { 6 } else { 7 });
}
