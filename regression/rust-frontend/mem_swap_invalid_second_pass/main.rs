use std::num::NonZeroU32;

struct Pair {
    n: NonZeroU32,
    c: char,
}

fn main() {
    let new = || Pair { n: NonZeroU32::MIN, c: 'a' };
    let (mut a, mut b) = (new(), new());
    let x = esbmc::any_u32();
    esbmc::assume(x != 0);
    unsafe { *(&raw mut b.n as *mut u32) = x };
    std::mem::swap(&mut a, &mut b);
    assert!(a.n.get() == x && b.n.get() == 1 && a.c == b.c);
}
