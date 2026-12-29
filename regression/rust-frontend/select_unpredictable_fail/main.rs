use std::hint::select_unpredictable;

fn main() {
    let c = esbmc::any_bool();
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    esbmc::assume(a != b);
    let r = select_unpredictable(c, a, b);
    assert!(r == a);
}
