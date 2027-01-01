const NONE: &*const u8 = &std::ptr::null();
fn main() {
    let x = esbmc::any_u8();
    let p = if x > 3 { &raw const x } else { *NONE };
    assert!(p.is_null() == (x <= 3));
}
