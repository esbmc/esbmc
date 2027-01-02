fn main() {
    let mut a = esbmc::any_u8();
    let mut b = 5u8;
    let old = a;
    {
        let v = vec![([&raw mut a, &raw mut b], 0u8)];
        let r = (v[0].0, 0u8);
        unsafe { *r.0[1] = 7 };
    }
    assert!(b == 7);
    assert!(a == old);
}
