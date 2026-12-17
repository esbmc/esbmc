fn pick(flag: bool) -> &'static i64 {
    if flag {
        &-9
    } else {
        &i64::MAX
    }
}

fn main() {
    let f = esbmc::any_bool();
    let r = pick(f);
    let s = pick(!f);
    assert!(*r != *s);
    assert!(*r + *s == i64::MAX - 9);
}
