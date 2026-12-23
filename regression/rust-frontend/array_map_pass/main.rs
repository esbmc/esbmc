#[derive(Clone, Copy, PartialEq)]
struct Pair {
    low: u8,
    double: u16,
}

fn increment(v: u8) -> u8 {
    v.wrapping_add(1)
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();

    let pairs = [x, y].map(|v| Pair {
        low: v,
        double: 2 * v as u16,
    });
    assert!(
        pairs[0]
            == Pair {
                low: x,
                double: 2 * x as u16
            }
    );
    assert!(pairs[1].low == y);
    let doubles = pairs.map(|p| p.double);
    assert!(doubles[1] == 2 * y as u16);

    // The closure sees the elements in order.
    let mut state = 0u32;
    let states = [x, y, 1].map(|v| {
        state = 2 * state + v as u32;
        state
    });
    assert!(states[2] == 4 * x as u32 + 2 * y as u32 + 1);
    assert!(states[0] == x as u32);

    assert!([x, 255].map(increment)[1] == 0);
    assert!([x, y].map(Some)[0] == Some(x));
    assert!([1u8, 2].map(|v| v.checked_sub(2)) == [None, Some(0)]);

    let mut count = 0;
    let units = [x, y].map(|_| count += 1);
    assert!(count == 2 && units.len() == 2);
}
