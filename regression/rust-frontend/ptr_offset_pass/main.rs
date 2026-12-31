fn main() {
    let i = (esbmc::any_u8() % 4) as usize;
    let a = [esbmc::any_u32(), 20, 30, 40];
    let p = a.as_ptr();
    unsafe {
        // The step is the element size, not a byte.
        assert!(p.add(i).addr() - p.addr() == i * 4);
        assert!(p.add(i).offset_from(p) == i as isize);
        assert!(p.offset_from(p.add(i)) == -(i as isize));
        assert!(p.add(3).sub(i).offset_from(p) == (3 - i) as isize);
        assert!(*p.add(1) == 20 && *p.offset(2) == 30 && *p.add(3).sub(1) == 30);
        assert!(p.add(i).offset(-(i as isize)) == p);
        // One past the end is a valid pointer to compute.
        assert!(p.add(4).offset_from(p) == 4);
    }
    let mut b = [1u8, 2, 3];
    let q = b.as_mut_ptr();
    unsafe {
        *q.add(2) = esbmc::any_u8();
        assert!(*q.add(1) == 2);
    }
}
