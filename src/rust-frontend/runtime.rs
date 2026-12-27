#![deny(unsafe_code)]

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
/// core's formatting code. An argument without an impl here is rejected. The
/// `*_with` methods take the `flags` and `width` of core's `FormattingOptions`;
/// the driver rejects a fill that is not ASCII, and a precision. `write!` to a
/// `String` calls `Append` instead.
pub mod format {
    pub trait Display {
        fn display(&self, out: &mut Vec<u8>);
        fn display_with(&self, out: &mut Vec<u8>, flags: u32, width: u16);
    }
    pub trait Debug {
        fn debug(&self, out: &mut Vec<u8>);
        fn debug_with(&self, out: &mut Vec<u8>, flags: u32, width: u16);
    }
    pub trait Radix {
        fn lower_hex_with(&self, out: &mut Vec<u8>, flags: u32, width: u16);
        fn upper_hex_with(&self, out: &mut Vec<u8>, flags: u32, width: u16);
        fn octal_with(&self, out: &mut Vec<u8>, flags: u32, width: u16);
        fn binary_with(&self, out: &mut Vec<u8>, flags: u32, width: u16);
    }

    /// Appends to a buffer of the user, which has to grow when and as much as in
    /// std: a pointer into it, or its capacity, tells. So each piece that core
    /// writes is one here too. `style` is the letter of the radix, or `d`.
    pub trait Append {
        fn append(&self, out: &mut Vec<u8>, style: u8, flags: u32, width: u16);
    }

    const PLAIN: u32 = 3 << 29 | b' ' as u32;
    const PLUS: u32 = 1 << 21;
    const ALTERNATE: u32 = 1 << 23;
    const ZERO_PAD: u32 = 1 << 24;
    const LEFT: u32 = 0;
    const RIGHT: u32 = 1;
    const CENTER: u32 = 2;

    // How much of `padding` goes before the text.
    #[inline]
    fn before(padding: usize, flags: u32, default: u32) -> usize {
        let align = match flags >> 29 & 3 {
            3 => default,
            align => align,
        };
        match align {
            LEFT => 0,
            CENTER => padding / 2,
            _ => padding,
        }
    }
    // core's `Formatter::pad`.
    #[inline]
    fn pad(text: &[u8], out: &mut Vec<u8>, flags: u32, width: u16) {
        let width = usize::from(width);
        let mut chars = 0;
        for byte in text {
            chars += usize::from(byte & 0xC0 != 0x80);
        }
        let padding = if width > chars { width - chars } else { 0 };
        let mut at = out.len() + before(padding, flags, LEFT);
        let end = out.len() + padding + text.len();
        out.extend_from_slice(&vec![flags as u8; width + text.len()]);
        for &byte in text {
            out[at] = byte;
            at += 1;
        }
        out.truncate(end);
    }
    // core's `Formatter::pad_integral`, but for the digits, of which there are
    // `digits <= most`. Returns where to write them and the length to cut `out` to.
    #[inline]
    fn pad_integral(
        out: &mut Vec<u8>,
        negative: bool,
        prefix: &str,
        (digits, most): (usize, usize),
        flags: u32,
        width: u16,
    ) -> (usize, usize) {
        let width = usize::from(width);
        let prefix = if flags & ALTERNATE != 0 { prefix } else { "" };
        let sign = negative || flags & PLUS != 0;
        let zeros = flags & ZERO_PAD != 0;
        let len = usize::from(sign) + prefix.len() + digits;
        let padding = if width > len { width - len } else { 0 };
        let left = if zeros {
            0
        } else {
            before(padding, flags, RIGHT)
        };
        let mut at = out.len() + left;
        let end = out.len() + len + padding;
        let most = 1 + prefix.len() + most;
        let room = if width > most { width } else { most };
        out.extend_from_slice(&vec![if zeros { b'0' } else { flags as u8 }; room]);
        if sign {
            out[at] = if negative { b'-' } else { b'+' };
        }
        at += usize::from(sign);
        for &byte in prefix.as_bytes() {
            out[at] = byte;
            at += 1;
        }
        (if zeros { end - digits } else { at }, end)
    }

    #[inline]
    fn fill(out: &mut Vec<u8>, byte: u8, count: usize) {
        let mut i = 0;
        while i < count {
            out.push(byte);
            i += 1;
        }
    }
    #[inline]
    fn append_text(text: &[u8], out: &mut Vec<u8>, flags: u32, width: u16) {
        let mut chars = 0;
        if width > 0 {
            for byte in text {
                chars += usize::from(byte & 0xC0 != 0x80);
            }
        }
        let padding = usize::from(width).saturating_sub(chars);
        let left = before(padding, flags, LEFT);
        fill(out, flags as u8, left);
        out.extend_from_slice(text);
        fill(out, flags as u8, padding - left);
    }
    #[inline]
    fn append_integral(
        digits: &[u8],
        out: &mut Vec<u8>,
        sign: &[u8],
        prefix: &[u8],
        flags: u32,
        width: u16,
    ) {
        let len = sign.len() + prefix.len() + digits.len();
        let padding = usize::from(width).saturating_sub(len);
        let zeros = flags & ZERO_PAD != 0;
        let left = before(padding, flags, RIGHT);
        if !zeros {
            fill(out, flags as u8, left);
        }
        out.extend_from_slice(sign);
        out.extend_from_slice(prefix);
        if zeros {
            fill(out, b'0', padding);
        }
        out.extend_from_slice(digits);
        if !zeros {
            fill(out, flags as u8, padding - left);
        }
    }

    trait Decimal: Sized {
        const DIGITS: usize;
        // The power of ten with as many digits as the largest value.
        const POWER: Self;
        fn count(self) -> usize;
        // Writes the digits at `at` and returns the index after them.
        fn write(self, out: &mut [u8], at: usize) -> usize;
    }
    macro_rules! decimal {
        ($($t:ty)*) => {$(
            impl Decimal for $t {
                const DIGITS: usize = <$t>::MAX.ilog10() as usize + 1;
                const POWER: $t = (10 as $t).pow(<$t>::MAX.ilog10());
                #[inline]
                fn count(self) -> usize {
                    let mut digits = 1;
                    let mut power = Self::POWER;
                    while power > 1 {
                        digits += usize::from(self >= power);
                        power /= 10;
                    }
                    digits
                }
                #[inline]
                fn write(self, out: &mut [u8], mut at: usize) -> usize {
                    let mut rest = self;
                    let mut power = Self::POWER;
                    let mut started = false;
                    while power > 0 {
                        let digit = (rest / power) as u8;
                        rest %= power;
                        started |= digit != 0 || power == 1;
                        out[at] = b'0' | digit;
                        at += usize::from(started);
                        power /= 10;
                    }
                    at
                }
            }
        )*};
    }
    decimal! { u8 u16 u32 u64 u128 usize }

    macro_rules! radix {
        ($unsigned:ty: $($name:ident, $bits:literal, $prefix:literal, $table:literal;)*) => {$(
            #[inline]
            fn $name(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
                const MOST: usize = <$unsigned>::BITS.div_ceil($bits) as usize;
                let n = *self as $unsigned;
                let mut digits = 1;
                let mut i = 1;
                while i < MOST {
                    digits += usize::from(n >> (i * $bits) != 0);
                    i += 1;
                }
                let (mut at, end) =
                    pad_integral(out, false, $prefix, (digits, MOST), flags, width);
                while i > 0 {
                    i -= 1;
                    let digit = (n >> (i * $bits)) as usize & ((1 << $bits) - 1);
                    if i < digits {
                        out[at] = $table[digit];
                    }
                    at += usize::from(i < digits);
                }
                out.truncate(end);
            }
        )*};
    }
    macro_rules! integers {
        ($($t:ty => $unsigned:ty, $magnitude:ident;)*) => {$(
            impl Display for $t {
                #[inline]
                fn display(&self, out: &mut Vec<u8>) {
                    // Room for every digit at once: a `push` at a symbolic length
                    // would have symex reallocate at each of them.
                    #[allow(unused_comparisons)]
                    if *self < 0 {
                        out.push(b'-');
                    }
                    let at = out.len();
                    out.extend_from_slice(&[b'0'; <$unsigned>::DIGITS]);
                    let end = $magnitude!(*self).write(out, at);
                    out.truncate(end);
                }
                #[inline]
                fn display_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
                    let digits = ($magnitude!(*self).count(), <$unsigned>::DIGITS);
                    #[allow(unused_comparisons)]
                    let (at, end) = pad_integral(out, *self < 0, "", digits, flags, width);
                    $magnitude!(*self).write(out, at);
                    out.truncate(end);
                }
            }
            impl Debug for $t {
                #[inline]
                fn debug(&self, out: &mut Vec<u8>) {
                    self.display(out);
                }
                #[inline]
                fn debug_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
                    self.display_with(out, flags, width);
                }
            }
            impl Append for $t {
                #[inline]
                fn append(&self, out: &mut Vec<u8>, style: u8, flags: u32, width: u16) {
                    let mut digits = Vec::new();
                    let (prefix, most): (&[u8], u32) = match style {
                        b'x' => {
                            self.lower_hex_with(&mut digits, PLAIN, 0);
                            (b"0x", <$t>::BITS / 4)
                        }
                        b'X' => {
                            self.upper_hex_with(&mut digits, PLAIN, 0);
                            (b"0x", <$t>::BITS / 4)
                        }
                        b'o' => {
                            self.octal_with(&mut digits, PLAIN, 0);
                            (b"0o", <$t>::BITS.div_ceil(3))
                        }
                        b'b' => {
                            self.binary_with(&mut digits, PLAIN, 0);
                            (b"0b", <$t>::BITS)
                        }
                        _ => {
                            $magnitude!(*self).display(&mut digits);
                            (b"", <$unsigned>::DIGITS as u32)
                        }
                    };
                    let prefix = if flags & ALTERNATE != 0 { prefix } else { b"" };
                    let positive: &[u8] = if flags & PLUS != 0 { b"+" } else { b"" };
                    #[allow(unused_comparisons)]
                    let negative = style == b'd' && *self < 0;
                    // One call for each length and sign, so that no copy has a
                    // symbolic length.
                    let mut len = 1;
                    while len <= most as usize {
                        if digits.len() == len {
                            let digits = &digits[..len];
                            if negative {
                                append_integral(digits, out, b"-", prefix, flags, width);
                            } else {
                                append_integral(digits, out, positive, prefix, flags, width);
                            }
                        }
                        len += 1;
                    }
                }
            }
            impl Radix for $t {
                radix! { $unsigned:
                    lower_hex_with, 4, "0x", b"0123456789abcdef";
                    upper_hex_with, 4, "0x", b"0123456789ABCDEF";
                    octal_with, 3, "0o", b"01234567";
                    binary_with, 1, "0b", b"01";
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
        #[inline]
        fn display_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
            // One call for each, so that the length of the text is not symbolic.
            if *self {
                pad(b"true", out, flags, width);
            } else {
                pad(b"false", out, flags, width);
            }
        }
    }
    impl Debug for bool {
        #[inline]
        fn debug(&self, out: &mut Vec<u8>) {
            self.display(out);
        }
        #[inline]
        fn debug_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
            self.display_with(out, flags, width);
        }
    }
    impl Display for char {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(self.encode_utf8(&mut [0; 4]).as_bytes());
        }
        #[inline]
        fn display_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
            let mut buffer = [0; 4];
            // A constant length for each call, as for `bool`.
            match self.encode_utf8(&mut buffer).len() {
                1 => pad(&buffer[..1], out, flags, width),
                2 => pad(&buffer[..2], out, flags, width),
                3 => pad(&buffer[..3], out, flags, width),
                _ => pad(&buffer, out, flags, width),
            }
        }
    }
    impl Display for str {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(self.as_bytes());
        }
        #[inline]
        fn display_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
            pad(self.as_bytes(), out, flags, width);
        }
    }
    impl Display for String {
        #[inline]
        fn display(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(self.as_bytes());
        }
        #[inline]
        fn display_with(&self, out: &mut Vec<u8>, flags: u32, width: u16) {
            pad(self.as_bytes(), out, flags, width);
        }
    }
    impl Append for bool {
        #[inline]
        fn append(&self, out: &mut Vec<u8>, _: u8, flags: u32, width: u16) {
            if *self {
                append_text(b"true", out, flags, width);
            } else {
                append_text(b"false", out, flags, width);
            }
        }
    }
    impl Append for char {
        #[inline]
        fn append(&self, out: &mut Vec<u8>, _: u8, flags: u32, width: u16) {
            let mut buffer = [0; 4];
            match self.encode_utf8(&mut buffer).len() {
                1 => append_text(&buffer[..1], out, flags, width),
                2 => append_text(&buffer[..2], out, flags, width),
                3 => append_text(&buffer[..3], out, flags, width),
                _ => append_text(&buffer, out, flags, width),
            }
        }
    }
    impl Append for str {
        #[inline]
        fn append(&self, out: &mut Vec<u8>, _: u8, flags: u32, width: u16) {
            append_text(self.as_bytes(), out, flags, width);
        }
    }
    impl Append for String {
        #[inline]
        fn append(&self, out: &mut Vec<u8>, _: u8, flags: u32, width: u16) {
            append_text(self.as_bytes(), out, flags, width);
        }
    }
    macro_rules! references {
        ($($trait:ident: $($method:ident($($option:ident: $u:ty),*)),*;)*) => {$(
            references! { @impl $trait, &T, $($method($($option: $u),*)),* }
            references! { @impl $trait, &mut T, $($method($($option: $u),*)),* }
        )*};
        (@impl $trait:ident, $r:ty, $($method:ident($($option:ident: $u:ty),*)),*) => {
            impl<T: $trait + ?Sized> $trait for $r {$(
                fn $method(&self, out: &mut Vec<u8>, $($option: $u),*) {
                    (**self).$method(out, $($option),*);
                }
            )*}
        };
    }
    references! {
        Display: display(), display_with(flags: u32, width: u16);
        Debug: debug(), debug_with(flags: u32, width: u16);
        Radix: lower_hex_with(flags: u32, width: u16), upper_hex_with(flags: u32, width: u16),
            octal_with(flags: u32, width: u16), binary_with(flags: u32, width: u16);
        Append: append(style: u8, flags: u32, width: u16);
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

#[allow(unsafe_code)]
pub mod locks {
    use std::pin::Pin;

    /// macOS's `OnceBox::get_or_init` for the `pthread_mutex_t` of a `Mutex`, all
    /// zeros while it is unlocked.
    pub fn get_or_init<T>(once: &mut *mut T) -> Pin<&'static T> {
        if once.is_null() {
            *once = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
        }
        unsafe { Pin::new_unchecked(&**once) }
    }

    /// The destructor of macOS's `Mutex`, which leaks a locked one.
    pub fn drop<T>(once: &mut *mut T) {
        let mutex = std::mem::replace(once, std::ptr::null_mut());
        if let Some(0) = unsafe { (mutex as *const i64).as_ref() } {
            std::mem::drop(unsafe { Box::from_raw(mutex) });
        }
    }
}

/// alloc's bodies of `String::from_utf16` and its byte-order forms, for which
/// rustc exports no MIR. Only `error` differs: alloc builds it from a private
/// field.
pub mod utf16 {
    use std::string::FromUtf16Error;

    // `FromUtf16Error(())`. The driver gives the body.
    pub fn error() -> FromUtf16Error {
        unreachable!()
    }
    #[inline]
    pub fn from_utf16(v: &[u16]) -> Result<String, FromUtf16Error> {
        let mut ret = String::with_capacity(v.len());
        for c in char::decode_utf16(v.iter().cloned()) {
            let Ok(c) = c else {
                return Err(error());
            };
            ret.push(c);
        }
        Ok(ret)
    }
    macro_rules! byte_order {
        ($strict:ident, $lossy:ident, $endian:literal, $decode:path) => {
            #[inline]
            #[allow(unsafe_code)]
            pub fn $strict(v: &[u8]) -> Result<String, FromUtf16Error> {
                let (chunks, []) = v.as_chunks::<2>() else {
                    return Err(error());
                };
                // SAFETY: any two bytes are a valid `u16`.
                match (cfg!(target_endian = $endian), unsafe {
                    v.align_to::<u16>()
                }) {
                    (true, ([], v, [])) => String::from_utf16(v),
                    _ => char::decode_utf16(chunks.iter().copied().map($decode))
                        .collect::<Result<_, _>>()
                        .map_err(|_| error()),
                }
            }
            #[inline]
            #[allow(unsafe_code)]
            pub fn $lossy(v: &[u8]) -> String {
                // SAFETY: any two bytes are a valid `u16`.
                match (cfg!(target_endian = $endian), unsafe {
                    v.align_to::<u16>()
                }) {
                    (true, ([], v, [])) => String::from_utf16_lossy(v),
                    (true, ([], v, [_remainder])) => String::from_utf16_lossy(v) + "\u{FFFD}",
                    _ => {
                        let (chunks, remainder) = v.as_chunks::<2>();
                        let string: String =
                            char::decode_utf16(chunks.iter().copied().map($decode))
                                .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
                                .collect();
                        if remainder.is_empty() {
                            string
                        } else {
                            string + "\u{FFFD}"
                        }
                    }
                }
            }
        };
    }
    byte_order!(
        from_utf16le,
        from_utf16le_lossy,
        "little",
        u16::from_le_bytes
    );
    byte_order!(from_utf16be, from_utf16be_lossy, "big", u16::from_be_bytes);
}
