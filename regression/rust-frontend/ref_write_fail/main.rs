fn inc(r: &mut u8) {
    *r += 1;
}

fn main() {
    let mut x = esbmc::any_u8();
    esbmc::assume(x < 10);
    let old = x;
    inc(&mut x);
    assert!(x == old);
}
