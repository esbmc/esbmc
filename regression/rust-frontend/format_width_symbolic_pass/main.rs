fn main() {
    let n = esbmc::any_i8();
    let s = format!("{n:>3}");
    assert!(s.len() == if n <= -100 { 4 } else { 3 });
    assert!((s.as_bytes()[0] == b' ') == (n > -10 && n < 100));
}
