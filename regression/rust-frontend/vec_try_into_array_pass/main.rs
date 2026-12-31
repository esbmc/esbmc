use std::convert::TryInto;

fn main() {
    let a = [esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32()];
    let v = vec![a[0], a[1], a[2]];
    let r: Result<[u32; 3], Vec<u32>> = v.try_into();
    assert!(r.is_ok_and(|b| b == a));
}
