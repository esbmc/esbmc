use std::borrow::Cow;

fn main() {
    let x = esbmc::any_u8();
    let a: Cow<[u8]> = Cow::from(vec![1, x]);
    let b: Cow<[u8]> = Cow::from(&[1, 2]);
    assert!(a != b);
}
