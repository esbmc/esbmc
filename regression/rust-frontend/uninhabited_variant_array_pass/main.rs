enum Void {}
#[allow(dead_code)]
enum E {
    A(char),
    B(Void),
    C,
}

fn main() {
    let e = [E::A('a'), E::C];
    let p = unsafe { (&raw const e as *const E).byte_add(4) };
    assert!(matches!(unsafe { p.read() }, E::C));
    let q = &raw const e as *const u32;
    assert!(unsafe { q.read() } == 'a' as u32);
    assert!(unsafe { q.add(1).read() } == 0xFFFF_FFFF);
    assert!(size_of::<E>() == 4);
}
