// Every level points to a larger instance, so the type table has no end.
struct Grow<'a, T>(T, Option<&'a Grow<'a, (T, T)>>);

fn main() {
    let g = Grow(1u8, None);
    assert!(g.0 == 1 && g.1.is_none());
}
