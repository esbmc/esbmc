fn set(p: *const u32, v: u32) { unsafe { (p as *mut u32).write(v) } }
fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let mut f = move || { n += 1; set(&x, n); x };
    assert!(f() == 1);
}
