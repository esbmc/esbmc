struct Guard([u8; 2]);
impl Drop for Guard {
    fn drop(&mut self) {
        let p = &raw mut self.0 as *mut u8;
        unsafe { *p.add(1) = 0 };
        assert!(self.0 == [1, 0]);
    }
}
fn main() {
    let guard = Guard([1, 2]);
    let x = 3u8;
    let mut n = 0u8;
    let f: Box<dyn FnOnce() -> u8> = Box::new(move || {
        n += guard.0[1];
        let p = &raw mut n;
        unsafe { *p += x };
        drop(guard);
        n
    });
    assert!(f() == 5);
}
