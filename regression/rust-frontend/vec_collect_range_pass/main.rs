// esbmc#12755
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let v: Vec<u8> = (0..2usize).map(|i| a[i]).collect();
    assert!(v.len() == 2 && v[0] == a[0]);
    assert!(v[1] == a[1]);
}
