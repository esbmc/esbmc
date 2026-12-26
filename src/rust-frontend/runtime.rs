#![forbid(unsafe_code)]

// The frontend replaces every call to an `any_*` function with a nondet value.
pub fn any_bool() -> bool {
    false
}
pub fn any_u8() -> u8 {
    0
}
pub fn any_u16() -> u16 {
    0
}
pub fn any_u32() -> u32 {
    0
}
pub fn any_u64() -> u64 {
    0
}
pub fn any_u128() -> u128 {
    0
}
pub fn any_usize() -> usize {
    0
}
pub fn any_i8() -> i8 {
    0
}
pub fn any_i16() -> i16 {
    0
}
pub fn any_i32() -> i32 {
    0
}
pub fn any_i64() -> i64 {
    0
}
pub fn any_i128() -> i128 {
    0
}
pub fn any_isize() -> isize {
    0
}
pub fn any_char() -> char {
    '\0'
}
pub fn any_f32() -> f32 {
    0.0
}
pub fn any_f64() -> f64 {
    0.0
}

pub fn assume(condition: bool) {
    assert!(condition);
}

/// What `format!` appends for each argument. The driver replaces a call of
/// `alloc::fmt::format` with calls of these, since rustc exports no MIR for
/// core's formatting code. An argument without an impl here is rejected.
pub mod format {
    pub trait Display {
        fn display(&self, out: &mut Vec<u8>);
    }
    pub trait Debug {
        fn debug(&self, out: &mut Vec<u8>);
    }

    macro_rules! integers {
        ($($t:ty => $unsigned:ty, $magnitude:ident;)*) => {$(
            impl Display for $t {
                #[inline]
                fn display(&self, out: &mut Vec<u8>) {
                    // Room for every digit at once: a `push` at a symbolic length
                    // would have symex reallocate at each of them.
                    const POWER: $unsigned = (10 as $unsigned).pow(<$unsigned>::MAX.ilog10());
                    const DIGITS: usize = <$unsigned>::MAX.ilog10() as usize + 1;
                    #[allow(unused_comparisons)]
                    if *self < 0 {
                        out.push(b'-');
                    }
                    let mut end = out.len();
                    out.extend_from_slice(&[b'0'; DIGITS]);
                    let mut rest: $unsigned = $magnitude!(*self);
                    let mut power = POWER;
                    let mut started = false;
                    while power > 0 {
                        let digit = (rest / power) as u8;
                        rest %= power;
                        started |= digit != 0 || power == 1;
                        out[end] = b'0' | digit;
                        end += usize::from(started);
                        power /= 10;
                    }
                    out.truncate(end);
                }
            }
            impl Debug for $t {
                #[inline]
                fn debug(&self, out: &mut Vec<u8>) {
                    self.display(out);
                }
            }
        )*};
    }
    macro_rules! signed {
        ($n:expr) => {
            $n.unsigned_abs()
        };
    }
    macro_rules! unsigned {
        ($n:expr) => {
            $n
        };
    }
    integers! {
        u8 => u8, unsigned;
        u16 => u16, unsigned;
        u32 => u32, unsigned;
        u64 => u64, unsigned;
        u128 => u128, unsigned;
        usize => usize, unsigned;
        i8 => u8, signed;
        i16 => u16, signed;
        i32 => u32, signed;
        i64 => u64, signed;
        i128 => u128, signed;
        isize => usize, signed;
    }

    impl Display for bool {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            let text = if *self { "true" } else { "false" };
            out.extend_from_slice(text.as_bytes());
        }
    }
    impl Debug for bool {
        #[inline]
        fn debug(&self, out: &mut Vec<u8>) {
            self.display(out);
        }
    }
    impl Display for char {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(self.encode_utf8(&mut [0; 4]).as_bytes());
        }
    }
    impl Display for str {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(self.as_bytes());
        }
    }
    impl Display for String {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(self.as_bytes());
        }
    }
    impl<T: Display + ?Sized> Display for &T {
        fn display(&self, out: &mut Vec<u8>) {
            (**self).display(out);
        }
    }
    impl<T: Display + ?Sized> Display for &mut T {
        fn display(&self, out: &mut Vec<u8>) {
            (**self).display(out);
        }
    }
    impl<T: Debug + ?Sized> Debug for &T {
        fn debug(&self, out: &mut Vec<u8>) {
            (**self).debug(out);
        }
    }
    impl<T: Debug + ?Sized> Debug for &mut T {
        fn debug(&self, out: &mut Vec<u8>) {
            (**self).debug(out);
        }
    }
}

/// `std::collections::HashMap`, to which the driver redirects std's types and
/// methods by name. Type parameters are matched by name too. Entries are found
/// by `==` alone, so the driver admits only keys whose `Hash` agrees with it.
///
/// If the crate has `unsafe` code or raw pointers, it could observe that the table
/// moves its entries when it grows. The driver then takes `moving_collections`,
/// where each entry has a box of its own. Its nodes do not move, so that symex
/// knows their number. That box makes Z3 much slower, so the other crates do not
/// have it.
pub mod collections {
    type Place<K, V> = Slot<K, V>;
    fn place<K, V>(slot: Slot<K, V>) -> Place<K, V> {
        slot
    }
    const ENTRIES_MOVE: bool = false;
    include!("collections.rs");
}
pub mod moving_collections {
    type Place<K, V> = Box<Slot<K, V>>;
    fn place<K, V>(slot: Slot<K, V>) -> Place<K, V> {
        Box::new(slot)
    }
    const ENTRIES_MOVE: bool = true;
    include!("collections.rs");
}
