use std::num::NonZeroU32;

struct Pair {
    n: NonZeroU32,
    c: char,
}

fn main() {
    let new = || Pair { n: NonZeroU32::MIN, c: 'a' };
    let (mut a, mut b) = (new(), new());
    unsafe { *(&raw mut b.n as *mut u32) = esbmc::any_u32() };
    std::mem::swap(&mut a, &mut b);
    a = new();
    assert!(a.c == 'a' && b.c == 'a');
}
