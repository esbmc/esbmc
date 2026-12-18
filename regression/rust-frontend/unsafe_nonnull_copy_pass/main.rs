use std::ptr::NonNull;

fn main() {
    let mut src = [esbmc::any_u32(); 4];
    let s = NonNull::new(src.as_mut_ptr()).unwrap();

    let mut dst = [0u32; 6];
    let d = NonNull::new(dst.as_mut_ptr()).unwrap();
    unsafe { s.copy_to_nonoverlapping(d, 3) };
    assert!(dst[0] == src[0] && dst[2] == src[2]);
    assert!(dst[3] == 0);

    let mut other = [0u32; 6];
    let o = NonNull::new(other.as_mut_ptr()).unwrap();
    unsafe { o.copy_from_nonoverlapping(s, 3) };
    assert!(other[0] == src[0] && other[2] == src[2]);
    assert!(other[3] == 0);

    // Overlapping ranges: the destination above and below the source.
    let mut a = [1u8, 2, 3, 4, 5];
    let p = NonNull::new(a.as_mut_ptr()).unwrap();
    unsafe { p.copy_to(p.add(1), 4) };
    assert!(a == [1, 1, 2, 3, 4]);
    let mut b = [1u8, 2, 3, 4, 5];
    let q = NonNull::new(b.as_mut_ptr()).unwrap();
    unsafe { q.copy_from(q.add(1), 4) };
    assert!(b == [2, 3, 4, 5, 5]);

    // The same methods on raw pointers.
    let mut c = [1u8, 2, 3];
    let r = c.as_mut_ptr();
    unsafe { r.copy_to(r.add(1), 2) };
    assert!(c == [1, 1, 2]);
}
