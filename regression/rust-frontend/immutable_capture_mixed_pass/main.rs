fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let mut f = move || {
        let p = &raw mut n;
        unsafe { *p += x };
        let q = &raw const x;
        assert!(unsafe { *q } == 5);
        n
    };
    assert!(f() == 5);
    assert!(f() == 10);
}
