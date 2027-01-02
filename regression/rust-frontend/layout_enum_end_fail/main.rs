// esbmc#12851: the enum is 8 bytes, so this reads past its end.
#[derive(Clone, Copy)]
enum E {
    A(u32),
    B(u32),
}
fn main() {
    let e = E::B(7);
    let p = &raw const e as *const u32;
    let x = unsafe { p.add(2).read() };
    assert!(x == x);
    let _ = (e, E::A(1));
}
