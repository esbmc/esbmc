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
pub mod collections {
    use std::borrow::Borrow;
    use std::cell::OnceCell;
    use std::hash::RandomState;
    use std::marker::PhantomData;
    use std::ops::Index;

    #[derive(Clone)]
    pub enum Slot<K, V> {
        Empty,
        Full(K, V),
    }
    impl<K, V> Slot<K, V> {
        fn take(&mut self) -> Option<(K, V)> {
            match std::mem::replace(self, Slot::Empty) {
                Slot::Full(k, v) => Some((k, v)),
                Slot::Empty => None,
            }
        }
    }
    pub struct Node<K, V> {
        slot: Slot<K, V>,
        next: Link<K, V>,
    }
    type Link<K, V> = Option<Box<Node<K, V>>>;

    // Symex unwinds a loop until its condition is the constant false, so every
    // loop below is bounded by the number of nodes, which no symbolic key changes.
    // For symex to know that number, the nodes are boxes linked to each other (it
    // does not propagate a pointer through a `Vec`) and no field is written only
    // for some keys. No loop is inside a branch: rustc places its body after the
    // code that follows the branch, where symex does not merge the two paths.
    pub struct HashMap<K, V, S> {
        // Every insertion adds a node, left empty if the key was present.
        head: Link<K, V>,
        nodes: usize,
        // std iterates in an order that depends on random keys. Here it is
        // arbitrary, chosen at the first iteration after a change: the positions
        // of the full nodes first, then arbitrary ones.
        order: OnceCell<Vec<usize>>,
        // Pads the model to the size of std's map, by which rustc lays out a type
        // that holds one.
        padding: usize,
        hasher: PhantomData<S>,
    }
    const _: () = assert!(
        size_of::<HashMap<u8, u8, RandomState>>() == size_of::<std::collections::HashMap<u8, u8>>()
    );

    // hashbrown's panic for a table of `capacity` entries that is too large: seven
    // of eight buckets are used, and each takes a control byte.
    fn check_capacity<T>(capacity: Option<usize>) {
        let bytes = match capacity {
            Some(capacity) if capacity < 15 => size_of::<T>().checked_mul(16),
            Some(capacity) => match capacity.checked_mul(8) {
                Some(eighths) => {
                    (size_of::<T>() + 1).checked_mul((eighths / 7).next_power_of_two())
                }
                None => None,
            },
            None => None,
        };
        if !matches!(bytes, Some(bytes) if bytes <= isize::MAX as usize - 48) {
            panic!("Hash table capacity overflow");
        }
    }

    fn find<'a, K: Borrow<Q>, V, Q: Eq + ?Sized>(
        mut link: &'a mut Link<K, V>,
        k: &Q,
    ) -> Option<&'a mut Slot<K, V>> {
        while let Some(node) = link {
            let Node { slot, next } = &mut **node;
            if matches!(&*slot, Slot::Full(key, _) if key.borrow() == k) {
                return Some(slot);
            }
            link = next;
        }
        None
    }

    // The slot of the node at `position`, an empty one if there is none.
    fn slot_at<K, V>(mut link: &Link<K, V>, position: usize) -> &Slot<K, V> {
        let mut found = &Slot::Empty;
        let mut i = 0;
        while let Some(node) = link {
            if i == position {
                found = &node.slot;
            }
            i += 1;
            link = &node.next;
        }
        found
    }

    impl<K, V> HashMap<K, V, RandomState> {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn with_capacity(capacity: usize) -> Self {
            check_capacity::<(K, V)>(Some(capacity));
            Self::default()
        }
    }
    impl<K, V, S> HashMap<K, V, S> {
        fn push(&mut self, slot: Slot<K, V>) {
            let next = self.head.take();
            self.head = Some(Box::new(Node { slot, next }));
            self.nodes += 1;
        }
        fn reserve_for<I: Iterator>(&mut self, iter: &I) {
            let hint = iter.size_hint().0;
            self.reserve(if self.is_empty() {
                hint
            } else {
                hint.wrapping_add(1) / 2
            });
        }
        fn arbitrary_order(&self) -> Vec<usize> {
            let len = self.len();
            let mut order: Vec<usize> = Vec::with_capacity(self.nodes);
            let mut chosen = 0;
            while chosen < self.nodes {
                let next = if self.nodes > 1 {
                    crate::any_usize()
                } else {
                    0
                };
                let mut valid = false;
                let mut i = 0;
                let mut link = &self.head;
                while let Some(node) = link {
                    valid |= i == next && matches!(node.slot, Slot::Full(..));
                    i += 1;
                    link = &node.next;
                }
                i = 0;
                while i < chosen {
                    valid &= order[i] != next;
                    i += 1;
                }
                crate::assume(valid || chosen >= len);
                order.push(next);
                chosen += 1;
            }
            order
        }
        fn order(&self) -> &[usize] {
            if self.order.get().is_none() {
                let _ = self.order.set(self.arbitrary_order());
            }
            match self.order.get() {
                Some(order) => order,
                None => &[],
            }
        }
        // Links the nodes in iteration order.
        fn arrange(&mut self) {
            if self.nodes < 2 {
                return;
            }
            let len = self.len();
            self.order();
            let Some(old) = self.order.take() else {
                return;
            };
            let mut arranged = Self::default();
            let mut order = Vec::with_capacity(old.len());
            while order.len() < old.len() {
                let position = old.len() - 1 - order.len();
                let mut slot = Slot::Empty;
                let mut i = 0;
                let mut link = &mut self.head;
                while let Some(node) = link {
                    if position < len && i == old[position] {
                        std::mem::swap(&mut slot, &mut node.slot);
                    }
                    i += 1;
                    link = &mut node.next;
                }
                arranged.push(slot);
                order.push(order.len());
            }
            // The rest of `arranged` is dropped as an empty map.
            arranged.nodes = 0;
            self.head = arranged.head.take();
            let _ = self.order.set(order);
        }
        fn take(&mut self) -> IntoIter<K, V> {
            self.arrange();
            let mut map = std::mem::take(self);
            IntoIter {
                next: 0,
                len: map.len(),
                node: map.head.take(),
            }
        }
        pub fn len(&self) -> usize {
            let mut len = 0;
            let mut link = &self.head;
            while let Some(node) = link {
                len += usize::from(matches!(node.slot, Slot::Full(..)));
                link = &node.next;
            }
            len
        }
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }
        pub fn clear(&mut self) {
            *self = Self::default();
        }
        pub fn iter(&self) -> Iter<'_, K, V> {
            Iter {
                head: &self.head,
                order: self.order(),
                next: 0,
                len: self.len(),
            }
        }
        pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
            self.arrange();
            IterMut {
                next: 0,
                len: self.len(),
                node: self.head.as_deref_mut(),
            }
        }
        pub fn keys(&self) -> Keys<'_, K, V> {
            Keys { inner: self.iter() }
        }
        pub fn values(&self) -> Values<'_, K, V> {
            Values { inner: self.iter() }
        }
        pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
            ValuesMut {
                inner: self.iter_mut(),
            }
        }
        pub fn into_keys(mut self) -> IntoKeys<K, V> {
            IntoKeys { inner: self.take() }
        }
        pub fn into_values(mut self) -> IntoValues<K, V> {
            IntoValues { inner: self.take() }
        }
        pub fn drain(&mut self) -> Drain<'_, K, V> {
            Drain {
                inner: self.take(),
                map: PhantomData,
            }
        }
        pub fn retain<F>(&mut self, mut f: F)
        where
            F: FnMut(&K, &mut V) -> bool,
        {
            self.arrange();
            self.order = OnceCell::new();
            let mut link = &mut self.head;
            while let Some(node) = link {
                if let Slot::Full(k, v) = &mut node.slot {
                    if !f(k, v) {
                        node.slot = Slot::Empty;
                    }
                }
                link = &mut node.next;
            }
        }
        pub fn reserve(&mut self, additional: usize) {
            check_capacity::<(K, V)>(self.len().checked_add(additional));
            self.order = OnceCell::new();
        }
        pub fn shrink_to_fit(&mut self) {
            self.order = OnceCell::new();
        }
        pub fn get<Q: Eq + ?Sized>(&self, k: &Q) -> Option<&V>
        where
            K: Borrow<Q>,
        {
            match self.get_key_value(k) {
                Some((_, v)) => Some(v),
                None => None,
            }
        }
        pub fn get_key_value<Q: Eq + ?Sized>(&self, k: &Q) -> Option<(&K, &V)>
        where
            K: Borrow<Q>,
        {
            let mut link = &self.head;
            while let Some(node) = link {
                if let Slot::Full(key, v) = &node.slot {
                    if key.borrow() == k {
                        return Some((key, v));
                    }
                }
                link = &node.next;
            }
            None
        }
        pub fn get_mut<Q: Eq + ?Sized>(&mut self, k: &Q) -> Option<&mut V>
        where
            K: Borrow<Q>,
        {
            match find(&mut self.head, k)? {
                Slot::Full(_, v) => Some(v),
                Slot::Empty => None,
            }
        }
        pub fn contains_key<Q: Eq + ?Sized>(&self, k: &Q) -> bool
        where
            K: Borrow<Q>,
        {
            self.get_key_value(k).is_some()
        }
        pub fn remove_entry<Q: Eq + ?Sized>(&mut self, k: &Q) -> Option<(K, V)>
        where
            K: Borrow<Q>,
        {
            self.order = OnceCell::new();
            find(&mut self.head, k)?.take()
        }
        pub fn remove<Q: Eq + ?Sized>(&mut self, k: &Q) -> Option<V>
        where
            K: Borrow<Q>,
        {
            match self.remove_entry(k) {
                Some((_, v)) => Some(v),
                None => None,
            }
        }
    }
    // std may grow the table before it looks for the key, so an insertion
    // changes the order even if the key is present.
    impl<K: Eq, V, S> HashMap<K, V, S> {
        pub fn insert(&mut self, k: K, v: V) -> Option<V> {
            match self.entry(k) {
                Entry::Occupied(mut entry) => Some(entry.insert(v)),
                Entry::Vacant(entry) => {
                    entry.insert(v);
                    None
                }
            }
        }
        pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
            self.order = OnceCell::new();
            self.push(Slot::Empty);
            let Some(node) = &mut self.head else {
                unreachable!()
            };
            let Node { slot, next } = &mut **node;
            match find(next, &key) {
                Some(slot) => Entry::Occupied(OccupiedEntry { slot }),
                None => Entry::Vacant(VacantEntry { slot, key }),
            }
        }
    }

    // The driver replaces a call with whether the crate has a `Drop` impl for `T`
    // or a type it holds, whose code could observe the order of the drops.
    pub fn drops_visibly<T>() -> bool {
        true
    }
    // std drops the entries in the order of its table.
    impl<K, V, S> Drop for HashMap<K, V, S> {
        fn drop(&mut self) {
            if drops_visibly::<(K, V)>() {
                self.arrange();
            }
        }
    }
    impl<K: Clone, V: Clone, S> Clone for HashMap<K, V, S> {
        fn clone(&self) -> Self {
            let mut map = Self::default();
            let mut link = &self.head;
            while let Some(node) = link {
                map.push(node.slot.clone());
                link = &node.next;
            }
            map
        }
        // hashbrown drops the old entries before it clones the new ones.
        fn clone_from(&mut self, source: &Self) {
            self.clear();
            *self = source.clone();
        }
    }
    impl<K: Eq, V: PartialEq, S> PartialEq for HashMap<K, V, S> {
        fn eq(&self, other: &Self) -> bool {
            let mut same = self.len() == other.len();
            let mut link = &self.head;
            while let Some(node) = link {
                if let Slot::Full(k, v) = &node.slot {
                    same = same
                        && match other.get(k) {
                            Some(w) => *v == *w,
                            None => false,
                        };
                }
                link = &node.next;
            }
            same
        }
    }
    impl<K, V, S> Default for HashMap<K, V, S> {
        fn default() -> Self {
            HashMap {
                head: None,
                nodes: 0,
                order: OnceCell::new(),
                padding: 0,
                hasher: PhantomData,
            }
        }
    }
    impl<K: Eq + Borrow<Q>, Q: Eq + ?Sized, V, S> Index<&Q> for HashMap<K, V, S> {
        type Output = V;
        fn index(&self, key: &Q) -> &V {
            match self.get(key) {
                Some(v) => v,
                None => panic!("no entry found for key"),
            }
        }
    }
    impl<K: Eq, V, S> Extend<(K, V)> for HashMap<K, V, S> {
        fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
            let iter = iter.into_iter();
            self.reserve_for(&iter);
            for (k, v) in iter {
                self.insert(k, v);
            }
        }
    }
    impl<'a, K: Eq + Copy, V: Copy, S> Extend<(&'a K, &'a V)> for HashMap<K, V, S> {
        fn extend<T: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: T) {
            let iter = iter.into_iter();
            self.reserve_for(&iter);
            for (k, v) in iter {
                self.insert(*k, *v);
            }
        }
    }
    impl<K: Eq, V, S> FromIterator<(K, V)> for HashMap<K, V, S> {
        fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
            let mut map = Self::default();
            map.extend(iter);
            map
        }
    }
    impl<K: Eq, V, const N: usize> From<[(K, V); N]> for HashMap<K, V, RandomState> {
        fn from(arr: [(K, V); N]) -> Self {
            Self::from_iter(arr)
        }
    }
    impl<'a, K, V, S> IntoIterator for &'a HashMap<K, V, S> {
        type Item = (&'a K, &'a V);
        type IntoIter = Iter<'a, K, V>;
        fn into_iter(self) -> Iter<'a, K, V> {
            self.iter()
        }
    }
    impl<'a, K, V, S> IntoIterator for &'a mut HashMap<K, V, S> {
        type Item = (&'a K, &'a mut V);
        type IntoIter = IterMut<'a, K, V>;
        fn into_iter(self) -> IterMut<'a, K, V> {
            self.iter_mut()
        }
    }
    impl<K, V, S> IntoIterator for HashMap<K, V, S> {
        type Item = (K, V);
        type IntoIter = IntoIter<K, V>;
        fn into_iter(mut self) -> IntoIter<K, V> {
            self.take()
        }
    }

    // `next` advances until the last slot, also at a call that returns `None`, so
    // that symex knows it: see `HashMap`. The first `len` nodes are the full ones.
    pub struct Iter<'a, K, V> {
        head: &'a Link<K, V>,
        order: &'a [usize],
        next: usize,
        len: usize,
    }
    impl<K, V> Clone for Iter<'_, K, V> {
        fn clone(&self) -> Self {
            Iter { ..*self }
        }
    }
    impl<'a, K, V> Iterator for Iter<'a, K, V> {
        type Item = (&'a K, &'a V);
        fn next(&mut self) -> Option<(&'a K, &'a V)> {
            if self.next == self.order.len() {
                return None;
            }
            let found = slot_at(self.head, self.order[self.next]);
            self.next += 1;
            if self.next > self.len {
                return None;
            }
            match found {
                Slot::Full(k, v) => Some((k, v)),
                Slot::Empty => unreachable!(),
            }
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            let left = self.len.saturating_sub(self.next);
            (left, Some(left))
        }
    }
    pub struct IterMut<'a, K, V> {
        node: Option<&'a mut Node<K, V>>,
        next: usize,
        len: usize,
    }
    impl<'a, K, V> Iterator for IterMut<'a, K, V> {
        type Item = (&'a K, &'a mut V);
        fn next(&mut self) -> Option<(&'a K, &'a mut V)> {
            let Node { slot, next } = self.node.take()?;
            self.node = next.as_deref_mut();
            self.next += 1;
            if self.next > self.len {
                return None;
            }
            match slot {
                Slot::Full(k, v) => Some((k, v)),
                Slot::Empty => unreachable!(),
            }
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            let left = self.len.saturating_sub(self.next);
            (left, Some(left))
        }
    }
    pub struct IntoIter<K, V> {
        node: Link<K, V>,
        next: usize,
        len: usize,
    }
    impl<K, V> Iterator for IntoIter<K, V> {
        type Item = (K, V);
        fn next(&mut self) -> Option<(K, V)> {
            let mut node = self.node.take()?;
            self.node = node.next.take();
            self.next += 1;
            if self.next > self.len {
                return None;
            }
            match node.slot.take() {
                Some(entry) => Some(entry),
                None => unreachable!(),
            }
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            let left = self.len.saturating_sub(self.next);
            (left, Some(left))
        }
    }
    pub struct Drain<'a, K, V> {
        inner: IntoIter<K, V>,
        map: PhantomData<&'a mut (K, V)>,
    }
    impl<K, V> Iterator for Drain<'_, K, V> {
        type Item = (K, V);
        fn next(&mut self) -> Option<(K, V)> {
            self.inner.next()
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            self.inner.size_hint()
        }
    }

    // The iterators over one half of each entry.
    macro_rules! halves {
        ($($name:ident<$($a:lifetime)?>($inner:ty) => $item:ty, $half:tt;)*) => {$(
            pub struct $name<$($a,)? K, V> {
                inner: $inner,
            }
            impl<$($a,)? K, V> Iterator for $name<$($a,)? K, V> {
                type Item = $item;
                fn next(&mut self) -> Option<$item> {
                    match self.inner.next() {
                        Some(entry) => Some(entry.$half),
                        None => None,
                    }
                }
                fn size_hint(&self) -> (usize, Option<usize>) {
                    self.inner.size_hint()
                }
            }
        )*};
    }
    halves! {
        Keys<'a>(Iter<'a, K, V>) => &'a K, 0;
        Values<'a>(Iter<'a, K, V>) => &'a V, 1;
        ValuesMut<'a>(IterMut<'a, K, V>) => &'a mut V, 1;
        IntoKeys<>(IntoIter<K, V>) => K, 0;
        IntoValues<>(IntoIter<K, V>) => V, 1;
    }
    impl<K, V> Clone for Keys<'_, K, V> {
        fn clone(&self) -> Self {
            Keys {
                inner: self.inner.clone(),
            }
        }
    }
    impl<K, V> Clone for Values<'_, K, V> {
        fn clone(&self) -> Self {
            Values {
                inner: self.inner.clone(),
            }
        }
    }
    // `len` is the trait's own, which compares the bounds of `size_hint`.
    macro_rules! exact_size {
        ($($t:ty),*) => {$(impl<K, V> ExactSizeIterator for $t {})*};
    }
    exact_size!(
        Iter<'_, K, V>, IterMut<'_, K, V>, IntoIter<K, V>, Drain<'_, K, V>, Keys<'_, K, V>,
        Values<'_, K, V>, ValuesMut<'_, K, V>, IntoKeys<K, V>, IntoValues<K, V>
    );

    // The variants are in std's order, by which the driver numbers them.
    pub enum Entry<'a, K, V> {
        Occupied(OccupiedEntry<'a, K, V>),
        Vacant(VacantEntry<'a, K, V>),
    }
    // Its slot is in use.
    pub struct OccupiedEntry<'a, K, V> {
        slot: &'a mut Slot<K, V>,
    }
    pub struct VacantEntry<'a, K, V> {
        slot: &'a mut Slot<K, V>,
        key: K,
    }
    impl<'a, K, V> Entry<'a, K, V> {
        pub fn or_insert(self, default: V) -> &'a mut V {
            match self {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(default),
            }
        }
        pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
            match self {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(default()),
            }
        }
        pub fn or_insert_with_key<F: FnOnce(&K) -> V>(self, default: F) -> &'a mut V {
            match self {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let value = default(&entry.key);
                    entry.insert(value)
                }
            }
        }
        pub fn or_default(self) -> &'a mut V
        where
            V: Default,
        {
            match self {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(V::default()),
            }
        }
        pub fn key(&self) -> &K {
            match self {
                Entry::Occupied(entry) => entry.key(),
                Entry::Vacant(entry) => entry.key(),
            }
        }
        pub fn and_modify<F: FnOnce(&mut V)>(self, f: F) -> Self {
            match self {
                Entry::Occupied(mut entry) => {
                    f(entry.get_mut());
                    Entry::Occupied(entry)
                }
                Entry::Vacant(entry) => Entry::Vacant(entry),
            }
        }
    }
    impl<'a, K, V> OccupiedEntry<'a, K, V> {
        pub fn key(&self) -> &K {
            match &*self.slot {
                Slot::Full(k, _) => k,
                Slot::Empty => unreachable!(),
            }
        }
        pub fn get(&self) -> &V {
            match &*self.slot {
                Slot::Full(_, v) => v,
                Slot::Empty => unreachable!(),
            }
        }
        pub fn get_mut(&mut self) -> &mut V {
            match self.slot {
                Slot::Full(_, v) => v,
                Slot::Empty => unreachable!(),
            }
        }
        pub fn into_mut(self) -> &'a mut V {
            match self.slot {
                Slot::Full(_, v) => v,
                Slot::Empty => unreachable!(),
            }
        }
        pub fn insert(&mut self, value: V) -> V {
            std::mem::replace(self.get_mut(), value)
        }
        pub fn remove_entry(self) -> (K, V) {
            match self.slot.take() {
                Some(entry) => entry,
                None => unreachable!(),
            }
        }
        pub fn remove(self) -> V {
            self.remove_entry().1
        }
    }
    impl<'a, K, V> VacantEntry<'a, K, V> {
        pub fn key(&self) -> &K {
            &self.key
        }
        pub fn into_key(self) -> K {
            self.key
        }
        pub fn insert(self, value: V) -> &'a mut V {
            *self.slot = Slot::Full(self.key, value);
            match self.slot {
                Slot::Full(_, v) => v,
                Slot::Empty => unreachable!(),
            }
        }
    }

    /// `std::collections::HashSet`: the keys of a `HashMap`, as in std.
    pub mod set {
        use super::{HashMap, Slot};
        use std::borrow::Borrow;
        use std::cell::OnceCell;
        use std::hash::RandomState;
        use std::ops::{BitAnd, BitOr, BitXor, Sub};

        pub struct HashSet<T, S> {
            map: HashMap<T, (), S>,
        }

        impl<T> HashSet<T, RandomState> {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_capacity(capacity: usize) -> Self {
                HashSet {
                    map: HashMap::with_capacity(capacity),
                }
            }
        }
        impl<T, S> HashSet<T, S> {
            pub fn len(&self) -> usize {
                self.map.len()
            }
            pub fn is_empty(&self) -> bool {
                self.map.is_empty()
            }
            pub fn clear(&mut self) {
                self.map.clear();
            }
            pub fn iter(&self) -> Iter<'_, T> {
                Iter {
                    inner: self.map.iter(),
                }
            }
            pub fn drain(&mut self) -> Drain<'_, T> {
                Drain {
                    inner: self.map.drain(),
                }
            }
            pub fn retain<F>(&mut self, mut f: F)
            where
                F: FnMut(&T) -> bool,
            {
                self.map.retain(|k, _| f(k));
            }
            pub fn reserve(&mut self, additional: usize) {
                self.map.reserve(additional);
            }
            pub fn shrink_to_fit(&mut self) {
                self.map.shrink_to_fit();
            }
            pub fn contains<Q: Eq + ?Sized>(&self, value: &Q) -> bool
            where
                T: Borrow<Q>,
            {
                self.map.contains_key(value)
            }
            pub fn get<Q: Eq + ?Sized>(&self, value: &Q) -> Option<&T>
            where
                T: Borrow<Q>,
            {
                match self.map.get_key_value(value) {
                    Some((k, _)) => Some(k),
                    None => None,
                }
            }
            pub fn remove<Q: Eq + ?Sized>(&mut self, value: &Q) -> bool
            where
                T: Borrow<Q>,
            {
                self.map.remove(value).is_some()
            }
            pub fn take<Q: Eq + ?Sized>(&mut self, value: &Q) -> Option<T>
            where
                T: Borrow<Q>,
            {
                match self.map.remove_entry(value) {
                    Some((k, _)) => Some(k),
                    None => None,
                }
            }
        }
        impl<T: Eq, S> HashSet<T, S> {
            pub fn insert(&mut self, value: T) -> bool {
                self.map.insert(value, ()).is_none()
            }
            pub fn replace(&mut self, value: T) -> Option<T> {
                self.map.order = OnceCell::new();
                self.map.push(Slot::Empty);
                let Some(node) = &mut self.map.head else {
                    unreachable!()
                };
                match super::find(&mut node.next, &value) {
                    Some(Slot::Full(k, _)) => Some(std::mem::replace(k, value)),
                    _ => {
                        node.slot = Slot::Full(value, ());
                        None
                    }
                }
            }
            // The slot with an element equal to that of `slot`, an empty one if
            // there is none.
            fn equal(&self, slot: &Slot<T, ()>) -> &Slot<T, ()> {
                let mut equal = &Slot::Empty;
                let mut link = &self.map.head;
                while let Some(node) = link {
                    if matches!((slot, &node.slot), (Slot::Full(a, _), Slot::Full(b, _)) if a == b)
                    {
                        equal = &node.slot;
                    }
                    link = &node.next;
                }
                equal
            }
            fn has(&self, slot: &Slot<T, ()>) -> bool {
                matches!(self.equal(slot), Slot::Full(..))
            }
            // The slot of the `i`th element in iteration order.
            fn nth(&self, i: Option<usize>) -> &Slot<T, ()> {
                let order = self.map.order();
                let position = match i {
                    Some(i) if i < self.len() => order[i],
                    _ => usize::MAX,
                };
                super::slot_at(&self.map.head, position)
            }
            pub fn is_subset(&self, other: &HashSet<T, S>) -> bool {
                let mut subset = true;
                let mut link = &self.map.head;
                while let Some(node) = link {
                    subset &= matches!(node.slot, Slot::Empty) | other.has(&node.slot);
                    link = &node.next;
                }
                subset
            }
            pub fn is_superset(&self, other: &HashSet<T, S>) -> bool {
                other.is_subset(self)
            }
            pub fn is_disjoint(&self, other: &HashSet<T, S>) -> bool {
                let mut disjoint = true;
                let mut link = &self.map.head;
                while let Some(node) = link {
                    disjoint &= !other.has(&node.slot);
                    link = &node.next;
                }
                disjoint
            }
            // As in std, `union` starts with the larger set and `intersection`
            // looks up the elements of the smaller one.
            pub fn difference<'a>(&'a self, other: &'a HashSet<T, S>) -> Difference<'a, T, S> {
                Difference {
                    inner: Chosen::new([self, other], false, Some(false), false),
                }
            }
            pub fn symmetric_difference<'a>(
                &'a self,
                other: &'a HashSet<T, S>,
            ) -> SymmetricDifference<'a, T, S> {
                SymmetricDifference {
                    inner: Chosen::new([self, other], false, Some(false), true),
                }
            }
            pub fn intersection<'a>(&'a self, other: &'a HashSet<T, S>) -> Intersection<'a, T, S> {
                let swapped = self.len() > other.len();
                Intersection {
                    inner: Chosen::new([self, other], swapped, Some(true), false),
                }
            }
            pub fn union<'a>(&'a self, other: &'a HashSet<T, S>) -> Union<'a, T, S> {
                let swapped = self.len() < other.len();
                Union {
                    inner: Chosen::new([self, other], swapped, None, true),
                }
            }
        }
        impl<T: Eq + Clone, S> HashSet<T, S> {
            // Adds the elements of `from`, only those that `other` has or lacks if
            // `wanted` says so, or if `swapped` the equal ones of `other`. `self`
            // has none of them.
            fn copy(&mut self, from: &Self, other: &Self, wanted: Option<bool>, swapped: bool) {
                let mut link = &from.map.head;
                while let Some(node) = link {
                    let equal = other.equal(&node.slot);
                    let has = matches!(equal, Slot::Full(..));
                    let slot = if wanted.is_some_and(|wanted| wanted != has) {
                        &Slot::Empty
                    } else if swapped && has {
                        equal
                    } else {
                        &node.slot
                    };
                    self.map.push(slot.clone());
                    link = &node.next;
                }
            }
        }

        impl<T: Clone, S> Clone for HashSet<T, S> {
            fn clone(&self) -> Self {
                HashSet {
                    map: self.map.clone(),
                }
            }
            fn clone_from(&mut self, source: &Self) {
                self.map.clone_from(&source.map);
            }
        }
        impl<T: Eq, S> PartialEq for HashSet<T, S> {
            fn eq(&self, other: &Self) -> bool {
                self.map == other.map
            }
        }
        impl<T, S> Default for HashSet<T, S> {
            fn default() -> Self {
                HashSet {
                    map: HashMap::default(),
                }
            }
        }
        impl<T: Eq, S> Extend<T> for HashSet<T, S> {
            fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
                self.map.extend(iter.into_iter().map(|k| (k, ())));
            }
        }
        impl<'a, T: Eq + Copy, S> Extend<&'a T> for HashSet<T, S> {
            fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
                self.extend(iter.into_iter().cloned());
            }
        }
        impl<T: Eq, S> FromIterator<T> for HashSet<T, S> {
            fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
                let mut set = Self::default();
                set.extend(iter);
                set
            }
        }
        impl<T: Eq, const N: usize> From<[T; N]> for HashSet<T, RandomState> {
            fn from(arr: [T; N]) -> Self {
                Self::from_iter(arr)
            }
        }
        impl<'a, T, S> IntoIterator for &'a HashSet<T, S> {
            type Item = &'a T;
            type IntoIter = Iter<'a, T>;
            fn into_iter(self) -> Iter<'a, T> {
                self.iter()
            }
        }
        impl<T, S> IntoIterator for HashSet<T, S> {
            type Item = T;
            type IntoIter = IntoIter<T>;
            fn into_iter(self) -> IntoIter<T> {
                IntoIter {
                    inner: self.map.into_iter(),
                }
            }
        }
        // std collects the iterator of the operation, which decides from which set
        // an element that both have comes. The clones are made in another order
        // here: the driver rejects a `Clone` impl of the crate.
        macro_rules! operators {
            ($($trait:ident, $method:ident, |$a:ident, $b:ident, $set:ident| $body:expr;)*) => {$(
                impl<T: Eq + Clone, S> $trait<&HashSet<T, S>> for &HashSet<T, S> {
                    type Output = HashSet<T, S>;
                    fn $method(self, rhs: &HashSet<T, S>) -> HashSet<T, S> {
                        let ($a, $b, mut $set) = (self, rhs, HashSet::default());
                        $body;
                        $set
                    }
                }
            )*};
        }
        operators! {
            BitOr, bitor, |a, b, set| {
                set.copy(a, b, None, a.len() < b.len());
                set.copy(b, a, Some(false), false)
            };
            BitAnd, bitand, |a, b, set| set.copy(a, b, Some(true), a.len() > b.len());
            BitXor, bitxor, |a, b, set| {
                set.copy(a, b, Some(false), false);
                set.copy(b, a, Some(false), false)
            };
            Sub, sub, |a, b, set| set.copy(a, b, Some(false), false);
        }

        // The elements of one set, or of one and then of the other, that a set
        // operation chooses. `next` looks for the first one from `seen` on. It does
        // not stop at the position it finds, which is symbolic, and counts its calls,
        // so that symex knows when there are no more: see `HashMap`.
        struct Chosen<'a, T, S> {
            sets: [&'a HashSet<T, S>; 2],
            // Whether the second set comes first.
            swapped: bool,
            // Whether the elements of the set that comes first must be in the other
            // one; None if that does not matter.
            wanted: Option<bool>,
            // Whether those of the other one follow that are not in the first.
            both: bool,
            // At least the number of positions to look at.
            nodes: usize,
            calls: usize,
            seen: usize,
        }
        impl<T, S> Clone for Chosen<'_, T, S> {
            fn clone(&self) -> Self {
                Chosen { ..*self }
            }
        }
        impl<'a, T, S> Chosen<'a, T, S> {
            fn new(
                sets: [&'a HashSet<T, S>; 2],
                swapped: bool,
                wanted: Option<bool>,
                both: bool,
            ) -> Self {
                let [a, b] = sets.map(|set| set.map.nodes);
                Chosen {
                    sets,
                    swapped,
                    wanted,
                    both,
                    nodes: if both { a + b } else { a.max(b) },
                    calls: 0,
                    seen: 0,
                }
            }
            // The numbers of nodes and of elements of the set that comes first, and
            // the number of elements of the other one.
            fn sizes(&self) -> (usize, usize, usize) {
                let [a, b] = self.sets.map(|set| (set.map.nodes, set.len()));
                if self.swapped {
                    (b.0, b.1, a.1)
                } else {
                    (a.0, a.1, b.1)
                }
            }
            // How many elements of each set std's iterators have left.
            fn left(&self) -> (usize, usize) {
                let (nodes, first, second) = self.sizes();
                (
                    first.saturating_sub(self.seen),
                    second.saturating_sub(self.seen.saturating_sub(nodes)),
                )
            }
        }
        impl<'a, T: Eq, S> Iterator for Chosen<'a, T, S> {
            type Item = &'a T;
            fn next(&mut self) -> Option<&'a T> {
                if self.calls == self.nodes {
                    return None;
                }
                let [a, b] = self.sets;
                let mut found = &Slot::Empty;
                let mut position = usize::MAX;
                let mut i = self.calls;
                while i < self.nodes {
                    let (in_a, in_b) = if self.swapped {
                        (i.checked_sub(b.map.nodes), Some(i))
                    } else {
                        (Some(i), i.checked_sub(a.map.nodes))
                    };
                    let (of_a, of_b) = (a.nth(in_a), b.nth(in_b));
                    let (a_in_b, b_in_a) = (b.has(of_a), a.has(of_b));
                    let (first, first_has, second, second_has) = if self.swapped {
                        (of_b, b_in_a, of_a, a_in_b)
                    } else {
                        (of_a, a_in_b, of_b, b_in_a)
                    };
                    let wanted = match self.wanted {
                        Some(wanted) => wanted == first_has,
                        None => true,
                    };
                    let slot = if matches!(first, Slot::Full(..)) && wanted {
                        first
                    } else if matches!(second, Slot::Full(..)) && self.both && !second_has {
                        second
                    } else {
                        &Slot::Empty
                    };
                    if position == usize::MAX && i >= self.seen && matches!(slot, Slot::Full(..)) {
                        found = slot;
                        position = i;
                    }
                    i += 1;
                }
                self.calls += 1;
                self.seen = position.saturating_add(1);
                match found {
                    Slot::Full(k, _) => Some(k),
                    Slot::Empty => None,
                }
            }
        }

        // `size_hint` is that of std's iterators, which look for the next element
        // when asked for it.
        macro_rules! operations {
            ($($name:ident, |$first:ident, $second:ident| $hint:expr;)*) => {$(
                pub struct $name<'a, T, S> {
                    inner: Chosen<'a, T, S>,
                }
                impl<T, S> Clone for $name<'_, T, S> {
                    fn clone(&self) -> Self {
                        $name {
                            inner: self.inner.clone(),
                        }
                    }
                }
                impl<'a, T: Eq, S> Iterator for $name<'a, T, S> {
                    type Item = &'a T;
                    fn next(&mut self) -> Option<&'a T> {
                        self.inner.next()
                    }
                    fn size_hint(&self) -> (usize, Option<usize>) {
                        let ($first, $second) = self.inner.left();
                        let (lower, upper) = $hint;
                        (lower, Some(upper))
                    }
                }
            )*};
        }
        operations! {
            Difference, |first, _second| (0, first);
            Intersection, |first, _second| (0, first);
            SymmetricDifference, |first, second| (0, first + second);
            Union, |first, second| (first, first + second);
        }

        impl<K> Clone for Iter<'_, K> {
            fn clone(&self) -> Self {
                Iter {
                    inner: self.inner.clone(),
                }
            }
        }
        macro_rules! keys {
            ($($name:ident<$($a:lifetime)?> => $item:ty;)*) => {$(
                pub struct $name<$($a,)? K> {
                    inner: super::$name<$($a,)? K, ()>,
                }
                impl<$($a,)? K> Iterator for $name<$($a,)? K> {
                    type Item = $item;
                    fn next(&mut self) -> Option<$item> {
                        match self.inner.next() {
                            Some((k, _)) => Some(k),
                            None => None,
                        }
                    }
                    fn size_hint(&self) -> (usize, Option<usize>) {
                        self.inner.size_hint()
                    }
                }
                impl<$($a,)? K> ExactSizeIterator for $name<$($a,)? K> {}
            )*};
        }
        keys! {
            Iter<'a> => &'a K;
            IntoIter<> => K;
            Drain<'a> => K;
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
