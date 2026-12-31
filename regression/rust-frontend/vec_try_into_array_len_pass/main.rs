use std::convert::TryInto;

fn main() {
    let x = esbmc::any_u8();
    let mut v = vec![x, 7];
    v.reserve(4);
    let r: Result<[u8; 3], Vec<u8>> = v.try_into();
    let v = r.unwrap_err();
    assert!(v.len() == 2 && v[0] == x && v[1] == 7);
    let r: Result<[u8; 1], Vec<u8>> = v.try_into();
    assert!(r.is_err_and(|v| v.len() == 2));
}
