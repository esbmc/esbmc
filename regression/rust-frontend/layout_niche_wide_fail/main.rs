trait T {
    fn get(&self) -> u8;
}
impl T for u8 {
    fn get(&self) -> u8 {
        *self
    }
}
fn main() {
    let a = [esbmc::any_u8(), 2];
    let s = vec![None, Some(&a[..])];
    assert!(s[0].is_none() && s[1].unwrap()[0] == a[0]);
    let t = [Some("ab"), None];
    assert!(t[0].unwrap().len() == 2 && t[1].is_none());
    let d: [Option<&dyn T>; 2] = [None, Some(&a[0])];
    assert!(d[0].is_none() && d[1].unwrap().get() == a[1]);
    let f: [Option<fn(u8) -> u8>; 2] = [None, Some(u8::reverse_bits)];
    assert!(f[0].is_none() && f[1].unwrap()(1) == 128);
}
