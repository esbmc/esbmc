// A titlecase letter such as U+01C5 has a lowercase form and is not uppercase.
fn main() {
    let c = esbmc::any_char();
    if c.to_lowercase().next() != Some(c) {
        assert!(c.is_uppercase());
    }
}
