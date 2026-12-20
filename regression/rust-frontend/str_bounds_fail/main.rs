fn byte(s: &str, i: usize) -> u8 {
    s.as_bytes()[i]
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i <= 3);
    assert!(byte("€", i) != 0);
}
