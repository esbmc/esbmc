struct Key([u8; 4]);

impl Drop for Key {
    fn drop(&mut self) {}
}

fn main() {
    let key = Key([1, 2, 3, 4]);
    let p = &raw const key.0 as *mut u8;
    unsafe { p.write_bytes(0, 4) };
    assert!(key.0 == [0; 4]);
}
