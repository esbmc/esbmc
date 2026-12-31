// `collect` and `extend` write each `()` through the vector's dangling pointer.
fn main() {
    let mut v: Vec<()> = (0..2u8).map(|_| ()).collect();
    v.extend((0..1u8).map(|_| ()));
    assert!(v.len() == 3);
}
