#[derive(Clone, Copy)]
struct Pair(u16, u16);

fn main() {
    let mut a = [Pair(1, 2), Pair(3, 4), Pair(5, 6)];
    let p = a.as_mut_ptr();
    unsafe { std::ptr::copy(p, p.byte_add(2), 2) };
    assert!(a[0].0 == 1 && a[0].1 == 1 && a[1].0 == 2);
    assert!(a[1].1 == 3 && a[2].0 == 4 && a[2].1 == 6);
}
