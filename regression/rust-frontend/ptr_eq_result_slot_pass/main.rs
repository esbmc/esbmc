// The local of a callee and the one its result is assigned to are both live.
struct Big([u64; 8]);

fn make(p: *const Big) -> Big {
    let x = Big([2; 8]);
    assert!(&raw const x != p);
    x
}

fn main() {
    let mut a = Big([1; 8]);
    let p = &raw const a;
    a = make(p);
    assert!(a.0[0] == 2);
}
