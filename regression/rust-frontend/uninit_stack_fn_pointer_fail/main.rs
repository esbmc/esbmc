use std::mem::MaybeUninit;

fn get(b: MaybeUninit<u32>) -> MaybeUninit<u32> {
    b
}
fn main() {
    let f: fn(MaybeUninit<u32>) -> MaybeUninit<u32> = get;
    let r = f(MaybeUninit::uninit());
    let x = unsafe { *r.as_ptr() };
    assert!(x == x);
}
