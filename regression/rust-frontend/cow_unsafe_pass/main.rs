// In a crate with `unsafe` code, each read of a `Cow` through a pointer is checked.
use std::borrow::Cow;

fn main() {
    let n = esbmc::any_u8();
    let mut c: Cow<str> = if n == 0 { "ab".into() } else { String::from("c").into() };
    let p = &raw mut c;
    let taken = unsafe { p.read() };
    unsafe { p.write(Cow::Borrowed("def")) };
    assert!(c.len() == 3);
    assert!(taken == if n == 0 { "ab" } else { "c" });
}
