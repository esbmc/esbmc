use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x != 0);
    let n = unsafe { NonZero::new_unchecked(x) };
    assert!(n.get() == x);
    assert!(n.ilog2() <= 31);
}
