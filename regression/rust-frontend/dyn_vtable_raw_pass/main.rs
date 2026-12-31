trait Get {
    fn get(&self) -> u32;
}
impl Get for u8 {
    fn get(&self) -> u32 {
        *self as u32
    }
}
impl Get for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

// Lifetimes and auto traits have no part in the vtable.
fn main() {
    let (byte, word) = (7u8, 70000u32);
    let wide = esbmc::any_bool();
    let p: *const (dyn Get + Send) = if wide {
        &raw const word
    } else {
        &raw const byte
    };
    let q: *const dyn Get = unsafe { *(&raw const p as *const *const dyn Get) };
    assert!(unsafe { (*q).get() } == if wide { 70000 } else { 7 });
}
