use std::mem::MaybeUninit;

fn get(b: MaybeUninit<u32>) -> MaybeUninit<u32> {
    b
}
fn main() {
    let f: fn(MaybeUninit<u32>) -> MaybeUninit<u32> = get;
    let r = f(MaybeUninit::new(3));
    assert!(unsafe { *r.as_ptr() } == 3);
}
