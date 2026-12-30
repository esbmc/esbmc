fn main() {
    let x = esbmc::any_u16();
    let mut v = Vec::<u16>::with_capacity(3);
    let spare = v.spare_capacity_mut();
    spare[0].write(x);
    spare[1].write(5);
    let s = unsafe { spare[..2].assume_init_mut() };
    s[1] += 1;
    unsafe { v.set_len(2) };
    assert!(v[0] == x && v[1] == 6);
}
