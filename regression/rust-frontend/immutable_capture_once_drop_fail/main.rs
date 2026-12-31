struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {}
}
fn main() {
    let guard = Guard(5);
    let mut n = 0u32;
    let f = move || {
        n += 1;
        let p = &raw const guard.0 as *mut u32;
        unsafe { *p = n };
        let read = guard.0;
        drop(guard);
        read
    };
    assert!(f() == 1);
}
