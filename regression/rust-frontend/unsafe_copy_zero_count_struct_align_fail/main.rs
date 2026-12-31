// esbmc#13179: an empty copy of elements that are not integers.
#[derive(Clone, Copy)]
struct Pair(#[allow(dead_code)] u8, u16);

fn main() {
    let mut a = [Pair(1, 2), Pair(3, 4)];
    let p = a.as_mut_ptr();
    let q = unsafe { p.byte_add(1) };
    unsafe { q.copy_to(p, 0) };
    assert!(a[0].1 == 2);
}
