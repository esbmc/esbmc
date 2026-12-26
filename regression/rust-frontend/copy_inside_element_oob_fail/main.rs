#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    let a = [Pair(1, 2), Pair(3, 4)];
    let mut b = [Pair(0, 0); 2];
    // The second element ends two bytes after `a`.
    let p = unsafe { a.as_ptr().byte_add(2) };
    unsafe { std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 2) };
}
