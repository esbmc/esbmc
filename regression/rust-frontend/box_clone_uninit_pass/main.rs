use std::mem::MaybeUninit;

// Copying uninitialised memory is allowed; only a read of its value is not.
fn main() {
    let a: Box<MaybeUninit<[u32; 2]>> = Box::new(MaybeUninit::uninit());
    let mut b = a.clone();
    b.write([esbmc::any_u32(), 2]);
    let v = unsafe { b.assume_init() };
    assert!(v[1] == 2);
}
