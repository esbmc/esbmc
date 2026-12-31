trait Get {
    fn get(&self) -> u64;
}
impl Get for u8 {
    fn get(&self) -> u64 {
        *self as u64
    }
}
impl Get for u64 {
    fn get(&self) -> u64 {
        *self
    }
}
#[repr(transparent)]
struct Wrap<T: ?Sized>(T);

// `Wrap<dyn Get>` has the layout and the metadata of `dyn Get`.
fn main() {
    let (byte, long) = (Wrap(7u8), Wrap(70000u64));
    let wide = esbmc::any_bool();
    let d: *const dyn Get = if wide {
        &raw const long.0
    } else {
        &raw const byte.0
    };
    let w = unsafe { *(&raw const d as *const *const Wrap<dyn Get>) };
    assert!(unsafe { (*w).0.get() } == if wide { 70000 } else { 7 });
    let direct: *const Wrap<dyn Get> = &raw const long;
    let copy = unsafe { *(&raw const direct) };
    assert!(unsafe { (*copy).0.get() } == 70000);
}
