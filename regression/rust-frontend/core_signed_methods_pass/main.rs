// Signed integer methods of core, lowered from their MIR, against an i16 model.
fn clamp(v: i16) -> i16 {
    if v > 127 {
        127
    } else if v < -128 {
        -128
    } else {
        v
    }
}

fn main() {
    let x = esbmc::any_i8();
    let y = esbmc::any_i8();
    let (wx, wy) = (x as i16, y as i16);
    assert!(x.saturating_add(y) as i16 == clamp(wx + wy));
    assert!(x.saturating_sub(y) as i16 == clamp(wx - wy));
    assert!(x.checked_add(y).is_none() == (clamp(wx + wy) != wx + wy));
    assert!(x.checked_sub(y).is_none() == (clamp(wx - wy) != wx - wy));
    assert!(x.checked_mul(y).is_none() == (clamp(wx * wy) != wx * wy));
    let (diff, overflow) = x.overflowing_sub(y);
    assert!(overflow == (clamp(wx - wy) != wx - wy) && diff == x.wrapping_sub(y));
    assert!(x.wrapping_add(y) as i16 == (wx + wy + 384) % 256 - 128);
    assert!(x.max(y) as i16 + x.min(y) as i16 == wx + wy && x.max(y) >= x.min(y));
    if x != i8::MIN {
        assert!(x.abs() as i16 == if wx < 0 { -wx } else { wx });
    }
}
