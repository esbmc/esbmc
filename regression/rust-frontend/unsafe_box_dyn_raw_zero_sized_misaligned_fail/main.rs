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
    let mut x = [esbmc::any_u32(), 1, 2, 3];
    let p: *mut dyn Value = (&raw mut x[1]) as *mut Unit;
    let a = unsafe { Box::from_raw(p) };
    let q: *mut dyn Value = (&raw mut x[2]) as *mut Unit;
    let b = unsafe { Box::from_raw(q) };
    assert!(a.get() == b.get());
}
