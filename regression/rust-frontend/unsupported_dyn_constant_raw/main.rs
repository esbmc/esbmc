trait Value {
    fn get(&self) -> u8;
}
impl Value for u8 {
    fn get(&self) -> u8 {
        *self
    }
}
const POINTER: *const dyn Value = &3u8;

fn main() {
    assert!(unsafe { (*POINTER).get() } == 3);
}
