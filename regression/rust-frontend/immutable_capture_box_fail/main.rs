fn main() {
    let x = 5u32;
    let f: Box<dyn Fn() -> u32> = Box::new(move || {
        let p = &raw const x as *mut u32;
        unsafe { *p = 1 };
        x
    });
    assert!(f() == 1);
}
