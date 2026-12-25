// The discriminants fit neither an i8 nor a u8: the tag is an i16.
#[derive(Clone, Copy)]
enum N {
    A = -3,
    B = 100,
    C = 200,
}
fn main() {
    let v = [N::A, N::B, N::C];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let n = v[i];
    assert!(core::mem::size_of::<N>() == 2);
    assert!(n as i64 == [-3, 100, 200][i]);
    let p = &raw const v as *const i16;
    assert!(unsafe { p.add(i).read() } as i64 == n as i64);
}
