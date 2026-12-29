fn set(b: &mut Box<i16>, v: i16) {
    **b = v;
}

fn main() {
    let v = esbmc::any_i16();
    let mut b = Box::new(0i16);
    set(&mut b, v);
    assert!(*b == 0);
}
