use std::cmp::Ordering;
fn main() {
    let a = esbmc::any_u16();
    let o = a.cmp(&7).then(Ordering::Less).reverse();
    assert!(o.is_ge() == (a <= 7));
}
