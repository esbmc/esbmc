fn main() {
    let mut a = 1u8;
    let mut b = 5u8;
    {
        let v = vec![([&raw mut a, &raw mut b], 0u8)];
        let r = (v[0].0, 0u8);
        unsafe { *r.0[1] = 7 };
    }
    assert!(b == 5);
    assert!(a == 1);
}
