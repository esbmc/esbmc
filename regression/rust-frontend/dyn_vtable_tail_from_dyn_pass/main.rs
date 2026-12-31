trait Get {
    fn get(&self) -> u32;
}
impl Get for u32 {
    fn get(&self) -> u32 {
        *self
    }
}
#[repr(C)]
struct Tail<T: ?Sized>(u8, T);

fn main() {
    let t = Tail(1, 70000u32);
    let _p: *const Tail<dyn Get> = &raw const t;
    let d: *const dyn Get = &raw const t as *const u32;
    let q = unsafe { *(&raw const d as *const *const Tail<dyn Get>) };
    assert!(unsafe { (*q).1.get() } == 70000);
}
