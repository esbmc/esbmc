#[derive(Clone)]
struct Region {
    start: (usize, usize),
    end: (u8, bool),
}

fn main() {
    let r = Region { start: (esbmc::any_usize(), 7), end: (esbmc::any_u8(), esbmc::any_bool()) };
    let mut c = r.clone();
    assert!(c.start == r.start);
    assert!(c.end.0 == r.end.0 && c.end.1 == r.end.1);
    c.start.0 = 0;
    c.end.0 = 1;
    assert!(r.start.1 == 7);
    assert!(c.start.1 == 7);
}
