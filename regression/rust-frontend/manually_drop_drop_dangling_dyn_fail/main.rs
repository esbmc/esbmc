use std::mem::ManuallyDrop;

struct Empty;
impl Drop for Empty {
    fn drop(&mut self) {}
}
// Its drop glue drops only the field of size zero.
#[allow(dead_code)]
struct Pair(u32, Empty);
trait Value {}
impl Value for Pair {}

fn main() {
    let raw = Box::into_raw(Box::new(ManuallyDrop::new(Pair(5, Empty))));
    let slot = raw as *mut ManuallyDrop<dyn Value>;
    unsafe { drop(Box::from_raw(raw)) };
    unsafe { ManuallyDrop::drop(&mut *slot) };
}
