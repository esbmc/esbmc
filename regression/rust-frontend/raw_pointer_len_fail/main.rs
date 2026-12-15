fn len(s: &[u16]) -> usize {
    let p = &raw const *s;
    p.len()
}

fn main() {
    let a = [esbmc::any_u16(); 4];
    assert!(len(&a) != 4);
}
