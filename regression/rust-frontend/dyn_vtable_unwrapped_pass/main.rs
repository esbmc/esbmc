trait Get {
    fn get(&self) -> u64;
}
impl Get for u64 {
    fn get(&self) -> u64 {
        *self
    }
}
#[repr(transparent)]
struct Wrap<T: ?Sized>(T);

// `dyn Get` has the layout and the metadata of `Wrap<dyn Get>`.
fn main() {
    let long = Wrap(70000u64);
    let w: *const Wrap<dyn Get> = &raw const long;
    let d = unsafe { *(&raw const w as *const *const dyn Get) };
    assert!(unsafe { (*d).get() } == 70000);
}
