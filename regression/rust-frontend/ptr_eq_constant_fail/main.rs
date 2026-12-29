// rustc may give two constants with equal contents one address.
fn main() {
    let (a, b): (&'static u32, &'static u32) = (&7, &7);
    assert!(!same(a, b));
}

fn same(a: *const u32, b: *const u32) -> bool {
    a == b
}
