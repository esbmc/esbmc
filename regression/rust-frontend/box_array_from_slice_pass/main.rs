use std::convert::{TryFrom, TryInto};

fn main() {
    let x = esbmc::any_u8();
    let b: Box<[u8]> = Box::new([x, 5]);
    let b = <Box<[u8; 3]>>::try_from(b).unwrap_err();
    let a: Box<[u8; 2]> = b.try_into().unwrap();
    let v: Box<[u8; 2]> = vec![5, x].try_into().unwrap();
    assert!(a[1] == 5 && a[0] == v[1]);
}
