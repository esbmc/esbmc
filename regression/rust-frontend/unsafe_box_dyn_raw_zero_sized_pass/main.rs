// A box of a value without bytes owns no memory: any aligned address will do.
trait Value {
    fn get(&self) -> u64;
}
#[repr(align(8))]
struct Unit;
impl Value for Unit {
    fn get(&self) -> u64 {
        0
    }
}

fn main() {
    let mut x = [esbmc::any_u64(), 1];
    let p: *mut dyn Value = (&raw mut x[1]) as *mut Unit;
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() == 0);
}
