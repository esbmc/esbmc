fn bump(f: &mut dyn FnMut(u32)) {
    f(2);
    f(3);
}

fn main() {
    let mut total = esbmc::any_u32();
    esbmc::assume(total < 100);
    let start = total;
    bump(&mut |d| total += d);
    assert!(total != start + 5);
}
