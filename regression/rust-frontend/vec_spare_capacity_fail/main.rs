fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v: Vec<u8> = Vec::with_capacity(3);
    v.push(x);
    v.spare_capacity_mut()[0].write(y);
    unsafe { v.set_len(2) };
    assert!(v[1] == x);
}
