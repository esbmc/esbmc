#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    // A symbolic start, into the middle of an array: the rest is kept.
    let a = [Pair(1, 2), Pair(3, 4), Pair(5, 6)];
    let mut b = [Pair(8, 8), Pair(8, 8), Pair(8, 8)];
    let k = esbmc::any_u8();
    esbmc::assume(k < 3);
    let p = unsafe { a.as_ptr().byte_add(2 * k as usize) };
    unsafe { std::ptr::copy_nonoverlapping(p, b.as_mut_ptr().byte_add(2), 2) };
    let k = k as u16;
    assert!(b[0].1 == k + 1 && b[1].0 == k + 2);
    assert!(b[1].1 == k + 3 && b[2].0 == k + 4);
    assert!(b[0].0 == 8 && b[2].1 == 8);
}
