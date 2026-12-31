// The impl of `Iterator` for `&mut I` would make the dispatcher call itself.
fn main() {
    let mut range = 0..3u8;
    let mut inner: &mut dyn Iterator<Item = u8> = &mut range;
    let outer: &mut dyn Iterator<Item = u8> = &mut inner;
    assert!(outer.next() == Some(0));
}
