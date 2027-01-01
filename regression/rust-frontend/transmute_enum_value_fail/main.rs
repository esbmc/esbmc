use std::mem::transmute;

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum Op {
    Load = 1,
    Store = 4,
    Halt = 200,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x == 1 || x == 4 || x == 200);
    let op = unsafe { transmute::<u8, Op>(x) };
    assert!(op != Op::Halt);
}
