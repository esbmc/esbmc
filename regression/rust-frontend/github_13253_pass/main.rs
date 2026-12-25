fn main() {
    let a = [1u32, 2, 3];
    let p = a.as_ptr();
    // The byte offset is 2^64 + 4, which is 4.
    let q = p.wrapping_add((1usize << 62) + 1);
    assert!(q == p.wrapping_add(1));
    assert!(unsafe { *q } == 2);
    assert!(unsafe { q.offset_from(p) } == 1);
    assert!(unsafe { p.offset_from(q) } == -1);
    assert!(unsafe { q.offset_from_unsigned(p) } == 1);
    assert!(q as usize - p as usize == 4);
    let r = q.wrapping_sub((1usize << 62) + 1);
    assert!(unsafe { r.offset_from(p) } == 0);
    let s = unsafe { p.add(2) }
        .wrapping_offset(isize::MIN)
        .wrapping_offset(-1);
    assert!(unsafe { s.offset_from(p) } == 1);
}
