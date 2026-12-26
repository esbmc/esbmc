use std::convert::TryInto;

#[repr(align(4))]
struct Z;

fn main() {
    let mut v = vec![Z, Z];
    if esbmc::any_bool() {
        v.push(Z);
    }
    let n = v.len();
    let r: Result<[Z; 3], Vec<Z>> = v.try_into();
    assert!(r.is_ok() == (n == 2));
    let r: Result<[u16; 0], Vec<u16>> = Vec::new().try_into();
    assert!(r.is_ok());
}
