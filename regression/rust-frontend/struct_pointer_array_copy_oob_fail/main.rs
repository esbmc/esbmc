struct W {
    p: [*const u8; 2],
    n: u8,
}
fn get(t: &[[*const u8; 2]; 2], i: usize) -> W {
    let w = W { p: t[i], n: 0 };
    w
}
fn main() {
    let a = [1u8, 3];
    let b = [2u8, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let r = get(&[[a.as_ptr(), b.as_ptr()], [b.as_ptr(), a.as_ptr()]], i);
    let x = unsafe { *r.p[0].wrapping_add(2) };
    assert!(x == x && r.n == 0);
}
