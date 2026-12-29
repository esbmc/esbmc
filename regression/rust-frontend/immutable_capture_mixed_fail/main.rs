fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let read = (move || {
        n += 1;
        let p = &raw const x as *mut u32;
        unsafe { *p = n };
        x
    })();
    assert!(read == 1);
}
