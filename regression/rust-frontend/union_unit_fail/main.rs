#[derive(Clone, Copy)]
union U {
    f: (),
    g: i32,
}

fn main() {
    let mut u = U { f: () };
    unsafe {
        u.g = 42;
        u.f = ();
        assert!(u.g == 42);
        assert!(u.g == 43);
    }
}
