struct Tagged {
    unit: (),
    value: u8,
}

fn main() {
    let v = esbmc::any_u8();
    let t = Tagged { unit: (), value: v };
    let _ = t.unit;
    assert!(t.value != v);
}
