// The closure captures `a` by move; its copy may take the storage of `a`.
struct Big([u64; 2]);

fn main() {
    let a = Big([1; 2]);
    let p = &raw const a;
    let moved = move || &raw const a != p;
    assert!(moved());
}
