const TAIL: &str = "abcd".split_at(2).1;

fn main() {
    let j = esbmc::any_usize();
    esbmc::assume(j < TAIL.len());
    assert!(TAIL.as_bytes()[j] != b'd');
}
