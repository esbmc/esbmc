use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    match NonZero::new(x) {
        Some(n) => {
            assert!(x != 0);
            assert!(n.get() == x);
        }
        None => assert!(x == 0),
    }
    let y = esbmc::any_i8();
    assert!(NonZero::new(y).is_some() == (y != 0));
}
