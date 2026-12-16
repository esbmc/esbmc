use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    let n = unsafe { NonZero::new_unchecked(x) };
    assert!(n.get() == x);
}
