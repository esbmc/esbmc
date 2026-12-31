use std::mem::MaybeUninit;

extern "C" {
    fn send(x: u32);
}

fn main() {
    let x = MaybeUninit::<u32>::uninit();
    unsafe { send(*x.as_ptr()) };
}
