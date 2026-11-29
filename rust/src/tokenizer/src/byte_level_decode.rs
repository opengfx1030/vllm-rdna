// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Fast GPT-2 byte-level detokenization that writes into a single `Vec<u8>`,
//! avoiding the `Vec<String>` / `String::join` assembly in fastokens' generic
//! `Decoder::decode` pipeline.

/// Reverse GPT-2 byte-to-unicode mapping: codepoint → original byte. The GPT-2
/// table only emits codepoints in U+0000..U+0143, so a flat array suffices.
/// Codepoints in that range the table never emits, such as raw whitespace in
/// an added token's content, map to `None`.
const CHAR_TO_BYTE: [Option<u8>; 324] = build_char_to_byte();

const fn is_nice(b: u8) -> bool {
    (b >= b'!' && b <= b'~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE
}

const fn build_char_to_byte() -> [Option<u8>; 324] {
    let mut table = [None; 324];
    let mut b: u16 = 0;
    while b < 256 {
        let cp = if is_nice(b as u8) {
            b as u32
        } else {
            256 + nice_offset(b as u8)
        };
        table[cp as usize] = Some(b as u8);
        b += 1;
    }
    table
}

const fn nice_offset(b: u8) -> u32 {
    let mut i: u16 = 0;
    let mut n: u32 = 0;
    while i < b as u16 {
        if !is_nice(i as u8) {
            n += 1;
        }
        i += 1;
    }
    n
}

const FLAG_DEFINED: u8 = 1;
const FLAG_SPECIAL: u8 = 2;
const FLAG_VALID_UTF8: u8 = 4;
const LEN_MASK: u32 = (1u32 << 29) - 1;
const FLAGS_SHIFT: u32 = 29;

/// Append the decoded bytes of a single GPT-2 byte-level token string.
///
/// Printable ASCII (`0x21..=0x7E`) maps identically in the GPT-2 table, so
/// pure-ASCII tokens copy via `extend_from_slice` without decoding chars.
#[inline]
pub(crate) fn decode_token_bytes(token: &str, bytes: &mut Vec<u8>) {
    if token.bytes().all(|b| b.is_ascii_graphic()) {
        bytes.extend_from_slice(token.as_bytes());
        return;
    }
    let start = bytes.len();
    for c in token.chars() {
        if let Some(&Some(b)) = CHAR_TO_BYTE.get(c as usize) {
            bytes.push(b);
        } else {
            // As in HF, a token with any non-GPT2 codepoint is raw text and
            // passes through whole: DeepSeek's U+FF5C and U+2581, or raw
            // characters in added tokens (e.g. `\n</parameter>`).
            bytes.truncate(start);
            bytes.extend_from_slice(token.as_bytes());
            break;
        }
    }
}

/// Decode byte-level encoded token strings into a single UTF-8 string,
/// matching the HuggingFace `tokenizers` `ByteLevel` decoder.
pub fn decode_byte_level<'a, I: IntoIterator<Item = &'a str>>(tokens: I) -> String {
    let iter = tokens.into_iter();
    let (lower, _) = iter.size_hint();
    let mut bytes: Vec<u8> = Vec::with_capacity(lower.saturating_mul(4));
    for token in iter {
        decode_token_bytes(token, &mut bytes);
    }
    String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

#[derive(Clone, Copy, Default)]
struct ByteLevelEntry {
    start: u32,
    len_and_flags: u32,
}

impl ByteLevelEntry {
    #[inline]
    fn from_parts(start: u32, len: u32, flags: u8) -> Self {
        debug_assert!(len <= LEN_MASK);
        Self {
            start,
            len_and_flags: (u32::from(flags) << FLAGS_SHIFT) | (len & LEN_MASK),
        }
    }

    #[inline]
    fn flags(self) -> u8 {
        (self.len_and_flags >> FLAGS_SHIFT) as u8
    }

    #[inline]
    fn len(self) -> usize {
        (self.len_and_flags & LEN_MASK) as usize
    }

    #[inline]
    fn is_defined(self) -> bool {
        self.flags() & FLAG_DEFINED != 0
    }

    #[inline]
    fn is_special(self) -> bool {
        self.flags() & FLAG_SPECIAL != 0
    }

    #[inline]
    fn is_valid_utf8(self) -> bool {
        self.flags() & FLAG_VALID_UTF8 != 0
    }

    #[inline]
    fn slice(self, arena: &[u8]) -> &[u8] {
        let start = self.start as usize;
        &arena[start..start + self.len()]
    }
}

/// Decoded vocabulary metadata returned by [`ByteLevelVocab::get`].
#[derive(Clone, Copy)]
pub(crate) struct ByteLevelToken<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) is_special: bool,
    pub(crate) is_valid_utf8: bool,
}

/// Pre-decoded contiguous byte arena for O(1) ID-to-bytes lookup on pure
/// `ByteLevel` tokenizers, avoiding per-token string lookups and char walks.
pub(crate) struct ByteLevelVocab {
    arena: Box<[u8]>,
    entries: Box<[ByteLevelEntry]>,
    covers_all_defined: bool,
}

impl ByteLevelVocab {
    pub(crate) const MAX_DENSE_VOCAB: usize = 1_048_576;

    pub(crate) fn build<'a>(
        total_span: usize,
        mut entry_for_id: impl FnMut(u32) -> Option<(&'a str, bool)>,
    ) -> Self {
        let dense_len = total_span.min(Self::MAX_DENSE_VOCAB);
        let covers_all_defined = total_span <= Self::MAX_DENSE_VOCAB;
        let mut entries = vec![ByteLevelEntry::default(); dense_len];
        let mut arena = Vec::with_capacity(dense_len.saturating_mul(6));

        for (raw_id, slot) in entries.iter_mut().enumerate() {
            let id = u32::try_from(raw_id).expect("dense_len capped below u32::MAX");
            let Some((token, is_special)) = entry_for_id(id) else {
                continue;
            };
            let start = arena.len();
            decode_token_bytes(token, &mut arena);
            let len = arena.len() - start;
            let Ok(start_u32) = u32::try_from(start) else {
                return Self {
                    arena: Vec::new().into_boxed_slice(),
                    entries: Vec::new().into_boxed_slice(),
                    covers_all_defined: false,
                };
            };
            let Ok(len_u32) = u32::try_from(len) else {
                return Self {
                    arena: Vec::new().into_boxed_slice(),
                    entries: Vec::new().into_boxed_slice(),
                    covers_all_defined: false,
                };
            };
            if len_u32 > LEN_MASK {
                return Self {
                    arena: Vec::new().into_boxed_slice(),
                    entries: Vec::new().into_boxed_slice(),
                    covers_all_defined: false,
                };
            }
            let valid_utf8 = std::str::from_utf8(&arena[start..]).is_ok();
            let mut flags = FLAG_DEFINED;
            if is_special {
                flags |= FLAG_SPECIAL;
            }
            if valid_utf8 {
                flags |= FLAG_VALID_UTF8;
            }
            *slot = ByteLevelEntry::from_parts(start_u32, len_u32, flags);
        }

        Self {
            arena: arena.into_boxed_slice(),
            entries: entries.into_boxed_slice(),
            covers_all_defined,
        }
    }

    #[inline]
    pub(crate) fn covers_all_defined(&self) -> bool {
        self.covers_all_defined
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn get(&self, id: u32) -> Option<ByteLevelToken<'_>> {
        let entry = *self.entries.get(id as usize)?;
        if !entry.is_defined() {
            return None;
        }
        Some(ByteLevelToken {
            bytes: entry.slice(&self.arena),
            is_special: entry.is_special(),
            is_valid_utf8: entry.is_valid_utf8(),
        })
    }

    /// Decode `token_ids` directly from the pre-decoded arena.
    ///
    /// Returns `None` if an out-of-table ID is encountered on a sparse/oversized
    /// vocabulary so the caller can fall back safely.
    pub(crate) fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Option<String> {
        let mut bytes = Vec::with_capacity(token_ids.len().saturating_mul(4));
        let mut all_valid_utf8 = true;
        for &id in token_ids {
            let entry = match self.entries.get(id as usize) {
                Some(&entry) => entry,
                None if self.covers_all_defined => continue,
                None => return None,
            };
            if !entry.is_defined() || (skip_special_tokens && entry.is_special()) {
                continue;
            }
            bytes.extend_from_slice(entry.slice(&self.arena));
            all_valid_utf8 &= entry.is_valid_utf8();
        }
        Some(if all_valid_utf8 {
            String::from_utf8(bytes).expect("concatenation of valid UTF-8 token slices")
        } else {
            String::from_utf8(bytes)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_byte_to_char_ref() -> [char; 256] {
        let mut table = ['\0'; 256];
        let mut next: u32 = 256;
        for b in 0..=255u8 {
            let cp = if is_nice(b) {
                b as u32
            } else {
                let cp = next;
                next += 1;
                cp
            };
            table[b as usize] = char::from_u32(cp).unwrap();
        }
        table
    }

    #[test]
    fn char_to_byte_roundtrips_every_byte() {
        let byte_to_char = build_byte_to_char_ref();
        for b in 0..=255u8 {
            let cp = byte_to_char[b as usize] as usize;
            assert!(cp < CHAR_TO_BYTE.len());
            assert_eq!(CHAR_TO_BYTE[cp], Some(b), "mismatch for byte {b:#x}");
        }
    }

    #[test]
    fn decode_ascii() {
        assert_eq!(decode_byte_level(["Hello"]), "Hello");
    }

    #[test]
    fn decode_space_marker() {
        // GPT-2 maps 0x20 → Ġ (U+0120).
        assert_eq!(
            decode_byte_level(["\u{120}Hello", "\u{120}world"]),
            " Hello world",
        );
    }

    #[test]
    fn decode_multibyte_euro() {
        // € → 0xE2 0x82 0xAC, each mapped to a specific GPT-2 char.
        let byte_to_char = build_byte_to_char_ref();
        let encoded: String =
            [0xE2u8, 0x82, 0xAC].iter().map(|&b| byte_to_char[b as usize]).collect();
        assert_eq!(decode_byte_level([encoded.as_str()]), "€");
    }

    #[test]
    fn decode_preserves_non_gpt2_chars() {
        let tok = "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>";
        assert_eq!(decode_byte_level([tok]), "<｜begin▁of▁sentence｜>");
    }

    #[test]
    fn decode_preserves_raw_chars_outside_gpt2_table() {
        // Added tokens store raw text, which may contain codepoints below
        // U+0144 that the GPT-2 table never emits.
        let toks = [
            "<parameter name=\"",
            "city",
            "\">",
            "\n</parameter>",
            "\t\u{7F}\u{A0}\u{AD}",
        ];
        assert_eq!(
            decode_byte_level(toks),
            "<parameter name=\"city\">\n</parameter>\t\u{7F}\u{A0}\u{AD}",
        );
    }

    #[test]
    fn decode_passes_through_whole_token_with_raw_chars() {
        // Characters that the GPT-2 table does emit (`Ġ`, `é`) stay verbatim
        // in a raw token instead of decoding to bytes 0x20 and 0xE9.
        assert_eq!(decode_byte_level(["\u{120}x\n"]), "\u{120}x\n");
        assert_eq!(decode_byte_level(["\ncafé"]), "\ncafé");
    }
}
