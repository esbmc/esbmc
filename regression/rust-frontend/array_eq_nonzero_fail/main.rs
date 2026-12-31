use std::num::NonZero;

fn main() {
    let a = [NonZero::new(1), NonZero::new(esbmc::any_u32())];
    let b = [NonZero::new(1), NonZero::new(9)];
    assert!(a == b);
}
