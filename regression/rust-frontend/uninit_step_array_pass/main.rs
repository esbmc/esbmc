#[repr(C)]
struct S(u16, u8);

fn main() {
    let a = [S(1, 2), S(3, 4)];
    let i = esbmc::any_usize();
    esbmc::assume(i < 1);
    let p = &raw const a[i].1;
    let x = unsafe { *p.add(2) };
    assert!(x == 3);
    let _ = (a[0].0, a[0].1);
}
