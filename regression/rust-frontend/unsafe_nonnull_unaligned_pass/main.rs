use core::ptr::NonNull;

fn main() {
    let mut a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let p = NonNull::new(a.as_mut_ptr()).unwrap();
    let v = unsafe { p.add(1).cast::<u32>().read_unaligned() };
    assert!(v == 0x0504_0302);
    unsafe { p.add(3).cast::<u32>().write_unaligned(0xAABB_CCDD) };
    assert!(a == [1, 2, 3, 0xDD, 0xCC, 0xBB, 0xAA, 8]);
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let x = esbmc::any_u32();
    unsafe { p.add(i).cast::<u32>().write_unaligned(x) };
    assert!(unsafe { p.add(i).cast::<u32>().read_unaligned() } == x);
    let mut w = [0u64; 2];
    let q = NonNull::new(w.as_mut_ptr()).unwrap();
    let y = esbmc::any_u64();
    unsafe { q.write_unaligned(y) };
    assert!(w[0] == y && w[1] == 0);
    assert!(unsafe { q.read_unaligned() } == y);
}
