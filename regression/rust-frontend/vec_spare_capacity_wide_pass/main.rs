fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let mut v: Vec<u32> = Vec::with_capacity(3);
    v.push(x);
    v.spare_capacity_mut()[1].write(y);
    v.spare_capacity_mut()[0].write(!y);
    unsafe { v.set_len(3) };
    assert!(v[0] == x && v[1] == !y && v[2] == y);
}
