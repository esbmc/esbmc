use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    assert!(NonZero::new(x).is_some());
}
