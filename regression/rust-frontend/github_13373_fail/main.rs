fn main() {
    let x = 5u32;
    let read = (move || {
        let p = &raw const x as *mut u32;
        unsafe { *p = 1 };
        x
    })();
    assert!(read == 1);
}
