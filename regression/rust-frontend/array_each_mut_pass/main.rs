fn main() {
    let x = esbmc::any_u8();
    let mut a = [1u8, 2, 3];
    {
        let [first, _, last] = a.each_mut();
        std::mem::swap(first, last);
        *last = x;
    }
    assert!(a[0] == 3);
    assert!(a[1] == 2);
    assert!(a[2] == x);
}
