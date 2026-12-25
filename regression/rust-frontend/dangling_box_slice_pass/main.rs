fn duplicate(b: &Box<[u16]>) -> Box<[u16]> {
    unsafe { std::ptr::read(b) }
}

fn main() {
    let x = esbmc::any_u16();
    let b: Box<[u16]> = Box::new([1, x, 3]);
    let c = duplicate(&b);
    assert!(c.len() == 3 && c[1] == x);
    std::mem::forget(c);
    assert!(b[2] == 3);
}
