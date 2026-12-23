#[derive(Clone, Copy)]
enum E {
    A(u32),
    B(u32),
}
fn main() {
    let x = esbmc::any_u32();
    let e = if esbmc::any_bool() { E::A(x) } else { E::B(x) };
    let p = &raw const e as *const u32;
    // rustc puts both payloads after a tag of four bytes.
    assert!(unsafe { p.add(1).read() } == x);
    assert!(unsafe { p.read() } == matches!(e, E::B(_)) as u32);
}
