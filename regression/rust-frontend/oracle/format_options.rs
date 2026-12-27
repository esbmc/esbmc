//! Compares the formatting of `runtime.rs` with std's, for the options of a
//! `format!` placeholder: every 8-bit integer, the boundaries of the wider types,
//! `bool`, `char` and text. For `write!` to a `String` it also compares the capacity
//! that is left. Link it with the runtime:
//!
//!     rustc --edition=2021 --crate-name esbmc --crate-type rlib \
//!       src/rust-frontend/runtime.rs --out-dir build/oracle
//!     rustc --edition=2021 --extern esbmc=build/oracle/libesbmc.rlib \
//!       regression/rust-frontend/oracle/format_options.rs -o build/oracle/format_options
//!     build/oracle/format_options

use esbmc::format::{Append, Debug, Display, Radix};
use std::fmt::Write;

const WIDTHS: [u16; 11] = [0, 1, 2, 3, 4, 5, 6, 9, 10, 20, 140];

fn compare(expected: &str, runtime: impl Fn(&mut Vec<u8>), what: &str) -> usize {
    // Text before the placeholder, which must stay.
    let mut out = b"ab".to_vec();
    runtime(&mut out);
    assert_eq!(out, format!("ab{expected}").as_bytes(), "{what}");
    1
}

fn compare_write(
    expected: impl Fn(&mut String),
    value: &(impl Append + ?Sized),
    end: &str,
    flags: u32,
    width: u16,
    what: &str,
) -> usize {
    let style = match end {
        "" | "?" => b'd',
        radix => radix.as_bytes()[0],
    };
    for room in [0, 1, 2, 3, 4, 8, 20] {
        let mut string = String::with_capacity(2 + room);
        string.push_str("ab");
        let mut out = Vec::with_capacity(2 + room);
        out.extend_from_slice(b"ab");
        expected(&mut string);
        value.append(&mut out, style, flags, width);
        assert_eq!(out, string.as_bytes(), "{what}");
        assert_eq!(out.capacity(), string.capacity(), "{what}, room {room}");
    }
    1
}

// Every placeholder `$prefix$options$suffix` of the list, whose width is `w`. The
// flags are those that rustc encodes for the options.
macro_rules! placeholders {
    ($v:expr, $method:path, $end:literal) => {{
        let v = &$v;
        const NONE: u32 = 3 << 29;
        const PLUS: u32 = 1 << 21;
        const ALTERNATE: u32 = 1 << 23;
        const ZERO: u32 = 1 << 24;
        const WIDTH: u32 = 1 << 27;
        let mut checked = 0;
        for width in WIDTHS {
            let w = usize::from(width);
            macro_rules! check {
                ($format:literal, $fill:literal, $align:expr, $flags:expr) => {{
                    let flags = $fill as u32 | $align | $flags | WIDTH;
                    let expected = format!(concat!("{:", $format, "w$", $end, "}"), v, w = w);
                    let what = format!("{expected:?} {} {width}", $format);
                    checked += compare(&expected, |out| $method(v, out, flags, width), &what);
                    let write = |out: &mut String| {
                        write!(out, concat!("{:", $format, "w$", $end, "}"), v, w = w).unwrap()
                    };
                    checked += compare_write(write, v, $end, flags, width, &what);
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
        }
        checked
    }};
}

fn integer<T>(values: Vec<T>) -> usize
where
    T: std::fmt::Display + std::fmt::Debug + std::fmt::LowerHex + std::fmt::UpperHex,
    T: std::fmt::Octal + std::fmt::Binary + Display + Debug + Radix + Append,
{
    let mut checked = 0;
    for v in values {
        checked += placeholders!(v, Display::display_with, "");
        checked += placeholders!(v, Debug::debug_with, "?");
        checked += placeholders!(v, Radix::lower_hex_with, "x");
        checked += placeholders!(v, Radix::upper_hex_with, "X");
        checked += placeholders!(v, Radix::octal_with, "o");
        checked += placeholders!(v, Radix::binary_with, "b");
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

fn main() {
    let mut checked = integers!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize)
        .iter()
        .sum::<usize>();
    for v in [false, true] {
        checked += placeholders!(v, Display::display_with, "");
        checked += placeholders!(v, Debug::debug_with, "?");
    }
    for v in ['a', '\0', 'é', '→', '😀'] {
        checked += placeholders!(v, Display::display_with, "");
    }
    for v in ["", "a", "é→", "abc😀", "a longer text"] {
        checked += placeholders!(v, Display::display_with, "");
        checked += placeholders!(String::from(v), Display::display_with, "");
    }
    checked += placeholders!(&&7i32, Display::display_with, "");
    checked += placeholders!(&mut 7u8, Radix::binary_with, "b");
    println!("{checked} comparisons agree");
}
