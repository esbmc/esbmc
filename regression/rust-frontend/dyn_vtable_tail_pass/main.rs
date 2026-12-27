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
#[repr(C)]
struct Tail<T: ?Sized>(u8, T);

// The metadata of a pointer to `Tail` also holds the alignment of its tail.
fn main() {
    let (byte, word) = (Tail(1, 7u8), Tail(2, 70000u32));
    let wide = esbmc::any_bool();
    let p: *const Tail<dyn Get + Send> = if wide {
        &raw const word
    } else {
        &raw const byte
    };
    let q = unsafe { *(&raw const p as *const *const Tail<dyn Get>) };
    let r: &Tail<dyn Get + Send> = unsafe { &*p };
    let r = unsafe { *(&raw const r) };
    assert!(unsafe { (*q).1.get() } == if wide { 70000 } else { 7 });
    assert!(r.0 == if wide { 2 } else { 1 });
}
