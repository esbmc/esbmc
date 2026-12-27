fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i <= 2);
    let mut s = String::from("abc");
    s.replace_range(i..i + 1, "zw");
    assert!(s.len() == 4 && s.as_bytes()[i] == b'z' && s.as_bytes()[i + 1] == b'w');
    assert!(i == 2 || s.as_bytes()[3] == b'c');
}
