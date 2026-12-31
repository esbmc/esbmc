fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let mut f = move || {
        n += 1;
        let p = &raw const x as *mut u32;
        let g = move |v: u32| {
            unsafe { *p = v + x };
        };
        g(n);
        x
    };
    assert!(f() == 6);
}
