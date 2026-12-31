fn main() {
    let n = esbmc::any_u8();
    let s = format!("{n:x}");
    // One digit below 16.
    assert!(s.len() == 2);
}
