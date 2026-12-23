#[derive(Clone)]
struct Named(u8);

fn main() {
    let x = esbmc::any_u8();
    let mut a = [Named(x), Named(2)];
    let b = a.clone();
    a[0].0 = 7;
    assert!(b[0].0 == x && b[1].0 == 2);

    let boxes = [Some(Box::new(x)), None];
    let mut copies = boxes.clone();
    if let Some(copy) = &mut copies[0] {
        **copy = 9;
    }
    assert!(boxes[0].as_deref() == Some(&x));
    assert!(copies[1].is_none());
}
