fn main() {
    let x = [1u32, 2];
    let mut o = Some(&x[0]);
    let none = esbmc::any_bool();
    let bits = if none {
        std::ptr::null()
    } else {
        &raw const x[1]
    };
    unsafe { *(&raw mut o as *mut *const u32) = bits };
    let p = o;
    assert!(p.is_none() == none && (none || *p.unwrap() == 2));
}
