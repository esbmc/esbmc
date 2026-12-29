#[derive(Clone, Copy)]
union U {
    f: (),
    g: i32,
}

fn main() {
    let mut u = U { f: () };
    unsafe {
        assert!(u.f == ());
        u.g = 42;
        u.f = ();
        assert!(u.g == 42);
        let unit = u.f;
        assert!(unit == ());
        assert!(u.g == 42);
    }
}
