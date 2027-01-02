// The payload starts at offset 0 and its fields are where rustc puts them.
enum E {
    A(u8, u32),
}
#[repr(align(8))]
enum L {
    A(u16),
}
fn main() {
    let (a, b) = (esbmc::any_u8(), esbmc::any_u32());
    let mut e = E::A(a, b);
    let p = &raw mut e as *mut u32;
    unsafe {
        assert!(p.read() == b && (p as *const u8).add(4).read() == a);
        p.write(b ^ 1);
    }
    let E::A(x, y) = e;
    assert!(x == a && y == b ^ 1);

    let l = [L::A(1), L::A(a as u16)];
    let q = &raw const l as *const u16;
    assert!(unsafe { q.add(4).read() } == a as u16);
    let [L::A(x), L::A(_)] = l;
    assert!(x == 1 && size_of::<E>() == 8 && size_of::<L>() == 8);
}
