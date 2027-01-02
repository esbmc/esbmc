fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let mut f = move |mut v: u32| {
        n += 1;
        let p = &raw const x as *mut u32;
        unsafe { std::ptr::swap(p, &mut v) };
        x + v
    };
    assert!(f(7) == 12);
}
