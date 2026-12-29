struct Key([u8; 4096]);

impl Drop for Key {
    fn drop(&mut self) {
        unsafe { core::ptr::write_bytes(&raw mut self.0 as *mut u8, 0, 4096) };
        assert!(self.0[3] == 0);
    }
}

fn main() {
    let key = Key([1; 4096]);
    assert!(key.0[0] == 1);
}
