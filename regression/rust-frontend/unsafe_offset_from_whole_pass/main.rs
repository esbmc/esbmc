fn main() {
    let a = [[0u8; 3]; 4];
    let p = a.as_ptr();
    let i: usize = esbmc::any_usize();
    let j: usize = esbmc::any_usize();
    esbmc::assume(i <= 12 && j <= 12);
    let q = unsafe { p.byte_add(i) };
    let r = unsafe { p.byte_add(j) };
    assert!(unsafe { q.byte_offset_from(r) } == i as isize - j as isize);
    assert!((q > r) == (i > j));
    assert!((q == r) == (i == j));
    if (i + 12 - j) % 3 == 0 {
        assert!(unsafe { q.offset_from(r) } * 3 == i as isize - j as isize);
        if i >= j {
            assert!(unsafe { q.offset_from_unsigned(r) } * 3 == i - j);
        }
    }
}
