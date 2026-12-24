#[derive(Clone)]
struct Buffer {
    data: Vec<u8>,
}
fn main() {
    let x = esbmc::any_u8();
    let mut b = Buffer { data: vec![x, 2] };
    let mut c = Buffer { data: vec![7] };
    b.clone_into(&mut c);
    b.data[0] = 7;
    assert!(c.data.len() == 2 && c.data[0] == x);
}
