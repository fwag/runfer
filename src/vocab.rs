//! The Qwen4 vocabulary: token id -> the bytes of its text.
//!
//! The file is `tools/.cache/tiktoken.model` (downloaded by `tools/tokens.py`).
//! It has one line per token, `<base64 of the bytes> <rank>`, and the rank is
//! the token id. The special tokens (ids from the end of the file up) are not
//! in it. A token is a sequence of bytes, not of characters: a multi-byte UTF-8
//! character can be split across two tokens, so one token alone may not be
//! valid UTF-8.

use crate::Result;
use std::path::{Path, PathBuf};

pub struct Vocab {
    /// The bytes of every token, indexed by id.
    tokens: Vec<Vec<u8>>,
}

impl Vocab {
    /// Where `tools/tokens.py` puts the file, relative to the repository root.
    pub fn default_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/.cache/tiktoken.model")
    }

    /// Reads the vocabulary file.
    pub fn load(path: &Path) -> Result<Self> {
        Self::parse(&std::fs::read_to_string(path)?)
    }

    /// Parses the text of the file. The ranks must be 0, 1, 2, ... in order, so
    /// that the line number is the id.
    pub fn parse(text: &str) -> Result<Self> {
        let mut tokens = Vec::new();
        for (line_number, line) in text.lines().enumerate() {
            let (encoded, rank) = line
                .split_once(' ')
                .ok_or_else(|| format!("vocabulary line {}: no space", line_number + 1))?;
            if rank.parse::<usize>().ok() != Some(line_number) {
                return Err(format!("vocabulary line {}: unexpected rank {rank}", line_number + 1).into());
            }
            let bytes = base64_decode(encoded)
                .ok_or_else(|| format!("vocabulary line {}: bad base64", line_number + 1))?;
            tokens.push(bytes);
        }
        Ok(Self { tokens })
    }

    /// Number of tokens in the file (ids from here up are special tokens).
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// The text of one token (lossy: bytes that are not valid UTF-8 become
    /// U+FFFD). Ids that are not in the file are special tokens: `<special ID>`.
    pub fn decode(&self, id: usize) -> String {
        match self.tokens.get(id) {
            Some(bytes) => String::from_utf8_lossy(bytes).into_owned(),
            None => format!("<special {id}>"),
        }
    }

    /// The text of a whole sequence. The bytes are joined before decoding, so a
    /// character split across tokens comes out whole.
    pub fn decode_all(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            match self.tokens.get(id) {
                Some(b) => bytes.extend_from_slice(b),
                None => bytes.extend_from_slice(format!("<special {id}>").as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Standard base64 (RFC 4648, alphabet A-Za-z0-9+/, `=` padding). Returns
/// `None` on any character outside the alphabet or on a wrong length.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let sextet = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let data = text.as_bytes();
    // Padding only at the end, at most two characters.
    let padding = data.iter().rev().take_while(|&&c| c == b'=').count();
    if padding > 2 || data.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(data.len() / 4 * 3);
    for group in data.chunks(4) {
        // Four sextets make a 24-bit number, which is three bytes.
        let mut bits = 0u32;
        let mut real = 0; // sextets that are not padding
        for &c in group {
            bits <<= 6;
            if c != b'=' {
                bits |= sextet(c)?;
                real += 1;
            }
        }
        if real < 2 {
            return None;
        }
        let bytes = bits.to_be_bytes(); // [0, b0, b1, b2]
        out.extend_from_slice(&bytes[1..real]); // 4 sextets -> 3 bytes, 3 -> 2, 2 -> 1
    }
    // `=` in the middle would have left a group with a hole: reject it.
    if data[..data.len() - padding].contains(&b'=') {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_with_and_without_padding() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9vYg==").unwrap(), b"foob");
        assert_eq!(base64_decode("Zm9vYmE=").unwrap(), b"fooba");
        assert_eq!(base64_decode("Zm9vYmFy").unwrap(), b"foobar");
        assert_eq!(base64_decode("IQ==").unwrap(), b"!");
        // Characters 62 and 63 of the alphabet.
        assert_eq!(base64_decode("+/8=").unwrap(), [0xfb, 0xff]);
    }

    #[test]
    fn base64_rejects_malformed_input() {
        for bad in ["Zm9", "Zm9v=", "Z===", "Zm=v", "Zm9!", "Zm9v====", "===="] {
            assert!(base64_decode(bad).is_none(), "{bad}");
        }
    }

    // " the", "a" and the first byte of a three-byte character (U+20AC).
    const SAMPLE: &str = "IHRoZQ== 0\nYQ== 1\n4g== 2\n";

    #[test]
    fn parses_lines_and_decodes() {
        let v = Vocab::parse(SAMPLE).unwrap();
        assert_eq!(v.decode(0), " the");
        assert_eq!(v.decode(1), "a");
        // A lone byte of a multi-byte character is not valid UTF-8: lossy.
        assert_eq!(v.decode(2), "\u{FFFD}");
        // Ids past the file are special tokens.
        assert_eq!(v.decode(3), "<special 3>");
        assert_eq!(v.decode(248_044), "<special 248044>");
    }

    #[test]
    fn decode_all_joins_bytes_before_decoding() {
        // 0xE2 + 0x82 0xAC are the three bytes of the euro sign, split in two tokens.
        let v = Vocab::parse("4g== 0\ngqw= 1\nYQ== 2\n").unwrap();
        assert_eq!(v.decode_all(&[2, 0, 1]), "a€");
        assert_eq!(v.decode_all(&[2, 9]), "a<special 9>");
    }

    #[test]
    fn rejects_bad_lines() {
        assert!(Vocab::parse("IQ==\n").is_err()); // no rank
        assert!(Vocab::parse("IQ== 1\n").is_err()); // rank out of order
        assert!(Vocab::parse("I 0\n").is_err()); // bad base64
    }

    #[test]
    fn real_file_if_present() {
        let path = Vocab::default_path();
        if !path.exists() {
            eprintln!("skipped: {} is missing", path.display());
            return;
        }
        let v = Vocab::load(&path).unwrap();
        assert_eq!(v.decode(279), " the");
        assert_eq!(v.decode(6105), " blue");
        assert_eq!(v.decode(248_044), "<special 248044>");
    }
}
