fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(a[0] < 128 && a[1] < 128);
    let mut s = String::new();
    s.push(a[0] as char);
    s.push(a[1] as char);
    s.retain(|c| c != 'x');
    let removed = (a[0] == b'x') as usize + (a[1] == b'x') as usize;
    assert!(s.len() == 2 - removed && (removed != 1 || s.as_bytes()[0] != b'x'));
}
