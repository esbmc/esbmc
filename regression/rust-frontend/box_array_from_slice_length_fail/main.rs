use std::convert::TryInto;

fn main() {
    let b: Box<[u8]> = Box::new([1, 5]);
    let a: Result<Box<[u8; 3]>, _> = b.try_into();
    assert!(a.is_ok());
}
