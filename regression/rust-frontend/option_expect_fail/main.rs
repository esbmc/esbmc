fn find(a: [u8; 3], v: u8) -> Option<usize> {
    let mut i = 0;
    while i < 3 {
        if a[i] == v {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn main() {
    let v = esbmc::any_u8();
    let a = [1, 2, 3];
    let i = find(a, v).expect("not found");
    assert!(a[i] == v);
}
