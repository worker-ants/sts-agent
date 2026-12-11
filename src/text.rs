//! Turns streamed LLM text into speakable chunks for the TTS.
//!
//! Chunks are cut right *before* a whitespace, so every later chunk starts
//! with its separating space. Byte-level BPE (Qwen2) attaches the leading
//! space to the following word, which makes chunk-wise tokenization match
//! tokenizing the whole reply at once.

#[derive(Default)]
pub struct SpeechChunker {
    buf: String,
    last_was_space: bool,
    emitted_any: bool,
}

impl SpeechChunker {
    /// Add an LLM delta; returns text that is ready to be spoken.
    pub fn push(&mut self, delta: &str) -> Option<String> {
        for c in delta.chars() {
            if let Some(c) = self.filter(c) {
                self.buf.push(c);
            }
        }
        let cut = self.buf.rfind(' ')?;
        if cut == 0 {
            return None;
        }
        let rest = self.buf.split_off(cut);
        let out = std::mem::replace(&mut self.buf, rest);
        self.emit(out)
    }

    /// End of the reply: flush the remainder.
    pub fn finish(&mut self) -> Option<String> {
        let out = std::mem::take(&mut self.buf);
        let out = out.trim_end().to_owned();
        self.emit(out)
    }

    fn emit(&mut self, s: String) -> Option<String> {
        let s = if self.emitted_any {
            s
        } else {
            s.trim_start().to_owned()
        };
        if s.trim().is_empty() {
            return None;
        }
        self.emitted_any = true;
        Some(s)
    }

    /// Drop markup and symbols that should not be read aloud; fold all
    /// whitespace runs into one space.
    fn filter(&mut self, c: char) -> Option<char> {
        let c = if c.is_whitespace() { ' ' } else { c };
        if c == ' ' {
            if self.last_was_space {
                return None;
            }
            self.last_was_space = true;
            return Some(' ');
        }
        if matches!(c, '*' | '#' | '`' | '~' | '|' | '>' | '_' | '[' | ']') || is_emoji(c) {
            return None;
        }
        self.last_was_space = false;
        Some(c)
    }
}

fn is_emoji(c: char) -> bool {
    matches!(c as u32,
        0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0x2B00..=0x2BFF | 0xFE00..=0xFE0F | 0x200D | 0xE0020..=0xE007F)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(deltas: &[&str]) -> Vec<String> {
        let mut c = SpeechChunker::default();
        let mut out: Vec<String> = deltas.iter().filter_map(|d| c.push(d)).collect();
        out.extend(c.finish());
        out
    }

    #[test]
    fn chunks_start_with_their_space_and_join_back() {
        let out = run(&["안녕", "하세요. 오늘", "은 **맑아요** 😀", "!"]);
        assert_eq!(out.concat(), "안녕하세요. 오늘은 맑아요 !");
        assert!(out.iter().skip(1).all(|s| s.starts_with(' ')));
    }

    #[test]
    fn newlines_and_markup_fold() {
        let out = run(&["# 제목\n\n- 항목", "  하나"]);
        assert_eq!(out.concat(), "제목 - 항목 하나");
    }
}
