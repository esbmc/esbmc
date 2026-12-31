#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    let mut a = [Pair(1, 2), Pair(3, 4), Pair(5, 6)];
    let p = a.as_mut_ptr();
    unsafe { std::ptr::copy_nonoverlapping(p, p.byte_add(2), 2) };
}
