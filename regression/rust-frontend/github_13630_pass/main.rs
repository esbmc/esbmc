fn main() {
    let x = 5u32;
    let f: Box<dyn Fn() -> u32> = Box::new(move || {
        let mut y = x;
        let p = &raw mut y;
        unsafe { *p = 1 };
        let q = &raw const x as *mut u32;
        x + y + unsafe { *q }
    });
    assert!(f() == 11);
}
