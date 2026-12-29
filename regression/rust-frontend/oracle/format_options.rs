//! Compares the formatting of `runtime.rs` with std's, for the options of a
//! `format!` placeholder: every 8-bit integer, the boundaries of the wider types,
//! `bool`, `char` and text, with and without a precision, and `{:?}` of every `char`
//! alone and in text. It also compares the capacity of the `String`, and that of one
//! that `write!` appends to.
//! Link it with the runtime:
//!
//!     rustc --edition=2021 -O --crate-name esbmc --crate-type rlib \
//!       src/rust-frontend/runtime.rs --out-dir build/oracle
//!     rustc --edition=2021 -O --extern esbmc=build/oracle/libesbmc.rlib \
//!       regression/rust-frontend/oracle/format_options.rs -o build/oracle/format_options
//!     build/oracle/format_options

use esbmc::format::{size, string, text, Append, Output};
use std::fmt::Write;

const WIDTHS: [u16; 11] = [0, 1, 2, 3, 4, 5, 6, 9, 10, 20, 140];
const PRECISIONS: [u16; 7] = [0, 1, 2, 3, 4, 6, 140];

fn style(end: &str) -> u8 {
    match end {
        "" => b'd',
        radix => radix.as_bytes()[0],
    }
}

// `expected` is `ab` and the placeholder, for which std first makes room for 4 bytes.
fn compare(
    expected: &String,
    value: &(impl Append + ?Sized),
    end: &str,
    flags: u32,
    width: u16,
    precision: u16,
    what: &str,
) -> usize {
    let mut size = size(4, 2);
    size.write(b"ab");
    value.append(&mut size, style(end), flags, width, precision);
    let mut text = text(size);
    text.write(b"ab");
    value.append(&mut text, style(end), flags, width, precision);
    let out = string(text);
    assert_eq!(&out, expected, "{what}");
    assert_eq!(out.capacity(), expected.capacity(), "{what}");
    1
}

fn compare_write(
    expected: impl Fn(&mut String),
    value: &(impl Append + ?Sized),
    end: &str,
    flags: u32,
    width: u16,
    precision: u16,
    what: &str,
) -> usize {
    for room in [0, 1, 2, 3, 4, 8, 20] {
        let mut string = String::with_capacity(2 + room);
        string.push_str("ab");
        let mut out = Vec::with_capacity(2 + room);
        out.extend_from_slice(b"ab");
        expected(&mut string);
        value.append(&mut out, style(end), flags, width, precision);
        assert_eq!(out, string.as_bytes(), "{what}");
        assert_eq!(out.capacity(), string.capacity(), "{what}, room {room}");
    }
    1
}

// Every placeholder `$prefix$options$suffix` of the list, whose width is `w`. The
// flags are those that rustc encodes for the options.
macro_rules! placeholders {
    ($v:expr, $end:literal) => {{
        let v = &$v;
        const NONE: u32 = 3 << 29;
        const PLUS: u32 = 1 << 21;
        const ALTERNATE: u32 = 1 << 23;
        const ZERO: u32 = 1 << 24;
        const WIDTH: u32 = 1 << 27;
        const PRECISION: u32 = 1 << 28;
        let mut checked = 0;
        for width in WIDTHS {
            let w = usize::from(width);
            macro_rules! check {
                ($format:literal, $fill:literal, $align:expr, $flags:expr) => {{
                    let flags = $fill as u32 | $align | $flags | WIDTH;
                    let expected = format!(concat!("ab{:", $format, "w$", $end, "}"), v, w = w);
                    let what = format!("{expected:?} {} {width}", $format);
                    checked += compare(&expected, v, $end, flags, width, 0, &what);
                    let write = |out: &mut String| {
                        write!(out, concat!("{:", $format, "w$", $end, "}"), v, w = w).unwrap()
                    };
                    checked += compare_write(write, v, $end, flags, width, 0, &what);
                }};
            }
            check!("", ' ', NONE, 0);
            check!("<", ' ', 0, 0);
            check!(">", ' ', 1 << 29, 0);
            check!("^", ' ', 2 << 29, 0);
            check!("*<", '*', 0, 0);
            check!("*^+", '*', 2 << 29, PLUS);
            check!("0>#", '0', 1 << 29, ALTERNATE);
            check!("+", ' ', NONE, PLUS);
            check!("#", ' ', NONE, ALTERNATE);
            check!("0", ' ', NONE, ZERO);
            check!("+0", ' ', NONE, PLUS | ZERO);
            check!("#0", ' ', NONE, ALTERNATE | ZERO);
            check!("*<+#0", '*', 0, PLUS | ALTERNATE | ZERO);
            for precision in PRECISIONS {
                let p = usize::from(precision);
                macro_rules! check {
                    ($format:literal, $fill:literal, $align:expr, $flags:expr) => {{
                        let flags = $fill as u32 | $align | $flags | WIDTH | PRECISION;
                        let write = |out: &mut String| {
                            write!(
                                out,
                                concat!("{:", $format, "w$.p$", $end, "}"),
                                v,
                                w = w,
                                p = p
                            )
                            .unwrap()
                        };
                        let expected = format!(
                            concat!("ab{:", $format, "w$.p$", $end, "}"),
                            v,
                            w = w,
                            p = p
                        );
                        let what = format!("{expected:?} {} {width}.{precision}", $format);
                        checked += compare(&expected, v, $end, flags, width, precision, &what);
                        checked += compare_write(write, v, $end, flags, width, precision, &what);
                    }};
                }
                check!("", ' ', NONE, 0);
                check!("*^", '*', 2 << 29, 0);
                check!("+#0", ' ', NONE, PLUS | ALTERNATE | ZERO);
            }
        }
        checked
    }};
}

fn integer<T>(values: Vec<T>) -> usize
where
    T: std::fmt::Display + std::fmt::Debug + std::fmt::LowerHex + std::fmt::UpperHex,
    T: std::fmt::Octal + std::fmt::Binary + Append,
{
    let mut checked = 0;
    for v in values {
        checked += placeholders!(v, "");
        checked += placeholders!(v, "?");
        checked += placeholders!(v, "x");
        checked += placeholders!(v, "X");
        checked += placeholders!(v, "o");
        checked += placeholders!(v, "b");
    }
    checked
}
macro_rules! integers {
    ($($t:ident)*) => {[$({
        let mut values = vec![$t::MIN, $t::MIN + 1, 9, 10, 99, 100, $t::MAX - 1, $t::MAX];
        values.extend((0..$t::BITS - 1).flat_map(|i| [1 << i, (1 << i) - 1]));
        values.extend((0..=u8::MAX).map(|n| n as $t));
        integer(values)
    }),*]};
}

// `{:?}` ignores the options for these, so without a width.
fn quoted(v: &(impl Append + std::fmt::Debug + ?Sized)) -> usize {
    const PLAIN: u32 = 3 << 29 | ' ' as u32;
    let expected = format!("ab{v:?}");
    let write = |out: &mut String| write!(out, "{v:?}").unwrap();
    compare(&expected, v, "?", PLAIN, 0, 0, &expected)
        + compare_write(write, v, "?", PLAIN, 0, 0, &expected)
}

fn main() {
    let mut checked = integers!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize)
        .iter()
        .sum::<usize>();
    for v in [false, true] {
        checked += placeholders!(v, "");
        checked += placeholders!(v, "?");
    }
    for v in ['a', '\0', 'é', '→', '😀'] {
        checked += placeholders!(v, "");
        checked += placeholders!(v, "?");
    }
    for v in ["", "a", "é→", "abc😀", "a longer text"] {
        checked += placeholders!(v, "");
        checked += placeholders!(v, "?");
        checked += placeholders!(String::from(v), "");
        checked += placeholders!(String::from(v), "?");
    }
    for c in '\0'..=char::MAX {
        checked += quoted(&c);
        checked += quoted(&*format!("a{c}bc"));
        checked += quoted(&*format!("{c}{c}"));
    }
    // Every text of up to 5 of these characters.
    let mut texts = vec![String::new()];
    for _ in 0..5 {
        let longer = texts.iter().flat_map(|text| {
            ['a', '"', '\'', '\n', '\x1f', 'é', '\u{301}', '\u{10ffff}']
                .map(|c| format!("{text}{c}"))
        });
        texts = longer.collect();
        checked += texts.iter().map(|text| quoted(&**text)).sum::<usize>();
    }
    checked += placeholders!(&&7i32, "");
    checked += placeholders!(&mut 7u8, "b");
    println!("{checked} comparisons agree");
}
