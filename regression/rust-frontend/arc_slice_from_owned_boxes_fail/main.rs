use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let v: Arc<[Box<u8>]> = Arc::from(vec![Box::new(x), Box::new(2)]);
    let b: Box<[Box<u8>]> = Box::new([Box::new(3), Box::new(x)]);
    let b: Arc<[Box<u8>]> = Arc::from(b);
    assert!(*v[1] == 2 && *b[0] == 3);
    assert!(*v[0] == x && *b[1] != x);
}
