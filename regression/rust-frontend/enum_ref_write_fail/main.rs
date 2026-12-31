fn bump(o: &mut Option<u8>) {
    if let Some(v) = o {
        *v = 9;
    }
}

fn main() {
    let x = esbmc::any_u8();
    let mut o = if x > 5 { Some(x) } else { None };
    bump(&mut o);
    if let Some(v) = o {
        assert!(v == x);
    }
}
