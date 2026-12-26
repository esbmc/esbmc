// None's tag is one more value of the niche that holds E's.
#[derive(Clone, Copy)]
enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let x = esbmc::any_u8();
    let mut o = Some(E::B(x));
    assert!(matches!(o, Some(E::B(y)) if y == x));
    o = None;
    assert!(o.is_none());
    let tag = unsafe { (&raw mut o).cast::<u32>() };
    assert!(unsafe { tag.read() } == 0xffff_ffff);
    unsafe { tag.write(0x11_0001) };
    assert!(matches!(o, Some(E::C)));
    o = Some(E::A(7, 'c'));
    assert!(matches!(o, Some(E::A(7, 'c'))));
}
