use std::mem::MaybeUninit;

fn pass(b: MaybeUninit<u8>) -> MaybeUninit<u8> {
    b
}

fn main() {
    let f: &dyn Fn(MaybeUninit<u8>) -> MaybeUninit<u8> = &(pass as fn(_) -> _);
    let r = f(MaybeUninit::uninit());
    let x = unsafe { *r.as_ptr() };
    assert!(x == x);
}
