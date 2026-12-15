const EMPTY: &str = "";

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(EMPTY.as_bytes()[i] == 0);
}
