#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    let a = [Pair(1, esbmc::any_u16()), Pair(3, 4)];
    let mut b = Pair(0, 0);
    let p = unsafe { a.as_ptr().byte_add(2) };
    unsafe { std::ptr::copy_nonoverlapping(p, &raw mut b, 1) };
    assert!(b.0 != 7);
}
