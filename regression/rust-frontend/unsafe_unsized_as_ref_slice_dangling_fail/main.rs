fn dangling() -> *const [u8] {
    let a = [1u8, 2, 3];
    &a[..] as *const [u8]
}

fn main() {
    let p = dangling();
    // The reference alone is invalid; its length is never read through it.
    let r = unsafe { p.as_ref().unwrap() };
    assert!(r.len() == 3);
}
