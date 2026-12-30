fn main() {
    let x = esbmc::any_u8();
    let src = [x, 2, 3];
    let mut v = Vec::with_capacity(8);
    v.push(9u8);
    v.spare_capacity_mut()[..src.len()].write_copy_of_slice(&src);
    unsafe { v.set_len(1 + src.len()) };
    assert!(v[0] == 9 && v[1] == x && v[2] == 2 && v[3] == 3);
}
