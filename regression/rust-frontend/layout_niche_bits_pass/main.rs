use std::num::NonZeroU32;
fn main() {
    let n = esbmc::any_u32();
    let mut e = NonZeroU32::new(n);
    let p = &raw mut e as *mut u32;
    assert!(unsafe { p.read() } == n);
    unsafe { p.write(0) };
    assert!(e.is_none());
    unsafe { p.write(9) };
    assert!(e == NonZeroU32::new(9));
    let c: [Option<char>; 2] = [None, Some('a')];
    let q = &raw const c as *const u32;
    assert!(unsafe { q.read() } == 0xffff_ffff && unsafe { q.add(1).read() } == 97);
}
