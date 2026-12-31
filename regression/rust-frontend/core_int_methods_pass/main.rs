// Integer methods of core, lowered from their MIR, against a u16 model.
fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let (wx, wy) = (x as u16, y as u16);
    assert!(x.wrapping_add(y) as u16 == (wx + wy) % 256);
    assert!(x.wrapping_sub(y) as u16 == (256 + wx - wy) % 256);
    assert!(x.wrapping_mul(y) as u16 == (wx * wy) % 256);
    let (sum, carry) = x.overflowing_add(y);
    assert!(carry == (wx + wy > 255) && sum == x.wrapping_add(y));
    let (diff, borrow) = x.overflowing_sub(y);
    assert!(borrow == (y > x) && diff == x.wrapping_sub(y));
    let (product, high) = x.overflowing_mul(y);
    assert!(high == (wx * wy > 255) && product == x.wrapping_mul(y));
    match x.checked_add(y) {
        Some(s) => assert!(s as u16 == wx + wy),
        None => assert!(wx + wy > 255),
    }
    assert!(x.checked_sub(y).is_none() == (y > x));
    assert!(x.checked_mul(y).is_some() == (wx * wy <= 255));
    assert!(x.saturating_add(y) as u16 == if wx + wy > 255 { 255 } else { wx + wy });
    assert!(x.saturating_sub(y) == if y > x { 0 } else { x - y });
    assert!(x.max(y) >= x && x.max(y) >= y && (x.max(y) == x || x.max(y) == y));
    assert!(x.min(y) <= x && x.min(y) <= y && x.min(y) as u16 + x.max(y) as u16 == wx + wy);
    assert!(x.checked_add(y).unwrap_or(0) as u16 == if wx + wy > 255 { 0 } else { wx + wy });
    if x < 16 {
        assert!(x.pow(2) as u16 == wx * wx);
    }
}
