#[derive(Clone)]
struct Buffer {
    data: Vec<u8>,
}
fn main() {
    let x = esbmc::any_u8();
    let mut b = Buffer { data: vec![x, 2] };
    let c = b.to_owned();
    b.data[0] = !x;
    assert!(c.data[0] == x && c.data[1] == 2);
    let mut a = [x, 5];
    let v = a[..].to_owned();
    let mut w = vec![1u8, 2, 3];
    a[..].clone_into(&mut w);
    a[0] = !x;
    assert!(v[0] == x && v[1] == 5);
    assert!(w.len() == 2 && w[0] == x && w[1] == 5);
}
