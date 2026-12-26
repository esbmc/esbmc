use std::convert::TryInto;

fn main() {
    let mut v = vec![1u8, 2, 3];
    if esbmc::any_bool() {
        v.pop();
    }
    let r: Result<[u8; 3], Vec<u8>> = v.try_into();
    assert!(r.is_ok());
}
