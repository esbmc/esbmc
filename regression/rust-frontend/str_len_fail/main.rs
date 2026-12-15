fn pick(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn main() {
    let s = pick(esbmc::any_bool());
    assert!(s.len() == 3);
}
