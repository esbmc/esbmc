struct Wrapper(*const [u8]);

fn main() {
    let a = [1u8, 2, 3, esbmc::any_u8()];
    let w = Wrapper(&a);
    let p: *const [u8] = unsafe { std::mem::transmute(w) };
    let s = unsafe { &*p };
    assert!(s.len() == 4 && s[3] == a[3]);
}
