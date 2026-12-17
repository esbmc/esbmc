// Both statics hold a reference to one allocation of `[42]`.
static FOO: &[i32] = &[42];
static BAR: &[i32] = &*FOO;

fn main() {
    assert!(FOO.as_ptr() == BAR.as_ptr());
    assert!(FOO[0] == 42 && BAR.len() == 1);
}
