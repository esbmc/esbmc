// `INNER` is itself a trait object, as in `unsupported_dyn_fn_nested`.
const INNER: &dyn Fn() -> u8 = &|| 3;
const OUTER: &dyn Fn() -> u8 = &INNER;

fn main() {
    assert!(OUTER() == 3);
}
