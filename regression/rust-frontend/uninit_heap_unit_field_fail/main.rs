struct Unit {
    a: u32,
    b: (),
}

fn main() {
    let v: Vec<Unit> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    unsafe {
        (*p).b = ();
        // `b` has no byte to initialise.
        let x = p.read();
        x.b;
        assert!(x.a == x.a);
    }
}
