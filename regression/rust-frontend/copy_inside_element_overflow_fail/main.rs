#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    let a = [Pair(1, 2), Pair(3, 4)];
    let mut b = Pair(0, 0);
    let p = unsafe { a.as_ptr().byte_add(2) };
    // The number of bytes wraps around to 0.
    unsafe { std::ptr::copy_nonoverlapping(p, &raw mut b, 1 << 62) };
}
