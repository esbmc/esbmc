fn main() {
    let n = esbmc::any_i8();
    let s = format!("{n:03}");
    // -100 to -128 have four characters.
    assert!(s.len() == 3);
}
