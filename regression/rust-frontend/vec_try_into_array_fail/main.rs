use std::convert::TryInto;

fn main() {
    let a = [esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32()];
    let v = vec![a[0], a[1], a[2]];
    let b: [u32; 3] = v.try_into().unwrap();
    assert!(b[0] == a[0] && b[1] == a[1]);
    assert!(b[2] == a[1]);
}
