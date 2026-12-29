fn main() {
    let wide = esbmc::any_bool();
    let width = if wide { 4 } else { 2 };
    let s = format!("{:>width$}", 7u8);
    assert!(s.len() == if wide { 4 } else { 2 });
}
