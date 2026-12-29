// rustc does not say whether `a` keeps its storage once it is moved out of.
struct Big([u64; 8]);

fn main() {
    let a = Big([1; 8]);
    let p = &raw const a;
    let b = a;
    assert!(p != &raw const b);
    assert!(b.0[0] == 1);
}
