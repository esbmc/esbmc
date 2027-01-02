trait Id {
    fn id(&self) -> u8;
}
struct Z;
impl Id for Z {
    fn id(&self) -> u8 {
        3
    }
}

fn main() {
    let p: *const dyn Id = std::ptr::dangling::<Z>();
    let r: &dyn Id = unsafe { *(&raw const p as *const &dyn Id) };
    assert!(r.id() == 3);
}
