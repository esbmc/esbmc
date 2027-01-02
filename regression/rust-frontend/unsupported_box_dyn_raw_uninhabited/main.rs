enum Never {}
trait Value {
    fn get(&self) -> u64;
}
impl Value for Never {
    fn get(&self) -> u64 {
        0
    }
}

fn main() {
    let p: *mut dyn Value = std::ptr::dangling_mut::<Never>();
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() == 0);
}
