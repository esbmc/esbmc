fn main() {
    let x = 5u32;
    let read = Some(1u32).map(move |v| {
        let p = &raw const x as *mut u32;
        unsafe { *p = v };
        x
    });
    assert!(read == Some(1));
}
