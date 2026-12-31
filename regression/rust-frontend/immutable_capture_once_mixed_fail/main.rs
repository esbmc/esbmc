fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let v = vec![1u8];
    let f = move || {
        n += 1;
        drop(v);
        let p = &raw const x as *mut u32;
        unsafe { *p = n };
        x
    };
    assert!(f() == 1);
}
