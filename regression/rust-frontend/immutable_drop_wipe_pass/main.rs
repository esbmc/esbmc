struct Key([u8; 4]);

impl Drop for Key {
    fn drop(&mut self) {
        let zero = [0u8; 2];
        let p = &raw mut self.0 as *mut u8;
        unsafe { p.write_bytes(0, 2) };
        unsafe { core::ptr::copy_nonoverlapping(&raw const zero as *const u8, p.add(2), 2) };
        assert!(self.0 == [0; 4]);
    }
}

fn main() {
    let key = Key([1, 2, 3, 4]);
    assert!(key.0[3] == 4);
}
