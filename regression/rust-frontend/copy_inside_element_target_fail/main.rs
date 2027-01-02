#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    let a = [Pair(1, 2), Pair(3, 4), Pair(5, 6)];
    let mut b = [Pair(8, 8), Pair(8, 8)];
    let k = esbmc::any_u8();
    esbmc::assume(k < 5);
    let p = unsafe { a.as_ptr().byte_add(2 * k as usize) };
    unsafe { std::ptr::copy_nonoverlapping(p, b.as_mut_ptr().byte_add(2), 1) };
    assert!(b[1].0 != 6);
}
