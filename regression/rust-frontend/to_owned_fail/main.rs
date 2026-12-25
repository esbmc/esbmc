#[derive(Clone)]
struct Buffer {
    data: Vec<u8>,
}
fn main() {
    let mut b = Buffer {
        data: vec![esbmc::any_u8(), 2],
    };
    let c = b.to_owned();
    b.data[0] = 7;
    assert!(c.data[0] == b.data[0]);
}
