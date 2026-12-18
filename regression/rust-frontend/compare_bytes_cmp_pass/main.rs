use std::cmp::Ordering;

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 250);
    let a = [n, 2, 3];
    let b = [n, 2, 4];
    let c = [n + 1, 0, 0];
    let sa: &[u8] = &a;
    let sb: &[u8] = &b;
    let sc: &[u8] = &c;
    assert!(sa.cmp(sb) == Ordering::Less);
    assert!(sb.cmp(sa) == Ordering::Greater);
    assert!(sa.cmp(sa) == Ordering::Equal);
    // The first differing byte decides, compared as unsigned.
    assert!(sa.cmp(sc) == Ordering::Less);
    let hi = [0x80u8, 0];
    let lo = [0x7fu8, 1];
    let (shi, slo): (&[u8], &[u8]) = (&hi, &lo);
    assert!(shi.cmp(slo) == Ordering::Greater);
    // A prefix is smaller.
    assert!(sa[..2].cmp(sa) == Ordering::Less);
}
