struct P(u8);
fn main() {
    let p = P(esbmc::any_u8());
    println!("{:p} {:p}", &p, &raw const p);
    assert!(p.0 <= 255);
}
