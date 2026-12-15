static FOO: &[i32] = &[42];
static BAR: &[i32] = &*FOO;

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 1);
    let p = &FOO[i] as *const i32;
    assert!(p != BAR.as_ptr(), "BAR borrows FOO's allocation");
}
