fn main() {
    let x = 5u32;
    let inner: Box<dyn Fn(u32) -> u32> = Box::new(move |v| v + x);
    let outer: Box<dyn Fn() -> u32> = Box::new(move || {
        let r = inner(1);
        unsafe { *(&raw const x as *mut u32) = r };
        x
    });
    assert!(outer() == 6);
}
