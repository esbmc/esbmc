// Each call allocates and frees its own box.
fn count(n: u8) -> Box<u8> {
    if n == 0 {
        Box::new(0)
    } else {
        let inner = count(n - 1);
        Box::new(*inner + 1)
    }
}

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 4);
    assert!(*count(n) == n);
}
