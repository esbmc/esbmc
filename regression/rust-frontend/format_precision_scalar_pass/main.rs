fn main() {
    let (flag, c) = (esbmc::any_bool(), esbmc::any_char());
    let short = format!("{flag:.1}{flag:3.2?}");
    assert!(short.as_str() == if flag { "ttr " } else { "ffa " });
    assert!(format!("{c:.0}").is_empty());
    assert!(format!("{c:.1}").len() == c.len_utf8());
    // The `Debug` of a `char` ignores it.
    assert!(format!("{:.0?}", 'x').as_str() == "'x'");
}
