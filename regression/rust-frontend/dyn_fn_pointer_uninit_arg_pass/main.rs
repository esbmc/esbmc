use std::mem::MaybeUninit;

fn pass(b: MaybeUninit<u8>) -> MaybeUninit<u8> {
    b
}

fn main() {
    let f: &dyn Fn(MaybeUninit<u8>) -> MaybeUninit<u8> = &(pass as fn(_) -> _);
    let r = f(MaybeUninit::new(7));
    let x = unsafe { *r.as_ptr() };
    assert!(x == 7);
}
