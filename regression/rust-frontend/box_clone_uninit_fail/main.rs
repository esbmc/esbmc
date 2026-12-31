use std::mem::MaybeUninit;

fn main() {
    let a: Box<MaybeUninit<[u32; 2]>> = Box::new(MaybeUninit::uninit());
    let b = a.clone();
    let v = unsafe { b.assume_init() };
    let _x = v[1];
}
