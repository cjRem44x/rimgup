//! Offline spell checking for the prompt boxes, using the Hunspell dictionaries installed on the
//! system. Text never leaves the process.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spellbook::Dictionary;

const MAX_SUGGESTIONS: usize = 5;

/// Common in image prompts, but missing from general dictionaries.
const PROMPT_WORDS: &[&str] = &[
    "anime", "bokeh", "chiaroscuro", "chibi", "cottagecore", "cyberpunk", "dieselpunk", "fisheye", "gouache", "grayscale",
    "greyscale", "hyperrealistic", "isometric", "kawaii", "lineart", "lofi", "lowpoly", "manga", "megapixel", "mecha",
    "photobash", "photoreal", "photorealism", "photorealistic", "pixelated", "retrowave", "sci", "fi", "solarpunk",
    "steampunk", "synthwave", "telephoto", "timelapse", "ukiyo", "vaporwave", "vignette", "voxel", "watercolor",
    "watercolour", "webcomic",
    // British spellings are fine too.
    "centre", "colour", "coloured", "colourful", "colours", "grey",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Mistake {
    /// Byte range in the text.
    pub range: Range<usize>,
    /// The same range in characters.
    pub chars: Range<usize>,
    pub word: String,
    /// Best first.
    pub suggestions: Vec<String>,
    /// Capitalised in the middle of a sentence, so probably a name.
    name: bool,
}

impl Mistake {
    /// The best correction, if it is close to what was typed and the word isn't likely a name.
    pub fn sure_fix(&self) -> Option<&str> {
        let allowed = if self.word.chars().count() > 4 { 2 } else { 1 };
        self.suggestions.first().filter(|s| !self.name && distance(&self.word, s) <= allowed).map(String::as_str)
    }
}

#[derive(Default)]
pub struct Speller {
    /// Filled in by a background thread; empty if no dictionary is installed.
    dictionaries: Arc<OnceLock<Vec<Dictionary>>>,
    /// Words the user added.
    pub custom: BTreeSet<String>,
    /// Suggestions are slow to compute, so they are kept while the program runs.
    suggestions: HashMap<String, Vec<String>>,
    /// The word a right-click menu is open for.
    pub menu: Option<Mistake>,
}

impl Speller {
    /// Loads the dictionaries in the background, then calls `ready`.
    pub fn new(custom: BTreeSet<String>, ready: impl FnOnce() + Send + 'static) -> Speller {
        let speller = Speller { custom, ..Speller::default() };
        let slot = speller.dictionaries.clone();
        std::thread::spawn(move || {
            let _ = slot.set(languages().iter().filter_map(|l| load(l)).collect());
            ready();
        });
        speller
    }

    /// Whether loading finished without finding any dictionary.
    pub fn unavailable(&self) -> bool {
        self.dictionaries.get().is_some_and(Vec::is_empty)
    }

    fn known(&self, word: &str) -> bool {
        let lower = word.to_lowercase();
        let base = lower.strip_suffix("'s").unwrap_or(&lower);
        PROMPT_WORDS.contains(&base)
            || self.custom.contains(&lower)
            || self.dictionaries.get().is_none_or(|d| d.is_empty() || d.iter().any(|d| d.check(word)))
    }

    /// Misspelled words in `text`. The word touching `cursor` (in characters) is still being typed,
    /// so it is skipped.
    pub fn check(&mut self, text: &str, cursor: Option<usize>) -> Vec<Mistake> {
        let mut found = Vec::new();
        for (range, chars) in words(text) {
            let word = text[range.clone()].replace('’', "'");
            if cursor == Some(chars.end) || self.known(&word) {
                continue;
            }
            let suggestions = match self.suggestions.get(&word) {
                Some(s) => s.clone(),
                None => {
                    let mut all: Vec<String> = Vec::new();
                    for dictionary in self.dictionaries.get().into_iter().flatten() {
                        let mut some = Vec::new();
                        dictionary.suggest(&word, &mut some);
                        all.extend(some.into_iter().filter(|s| !all.contains(s)).collect::<Vec<_>>());
                    }
                    prefer_missing_letter(&word, &mut all);
                    all.truncate(MAX_SUGGESTIONS);
                    self.suggestions.insert(word.clone(), all.clone());
                    all
                }
            };
            let before = text[..range.start].trim_end_matches(|c: char| c.is_whitespace() || "\"'“‘(".contains(c));
            let name = word.starts_with(char::is_uppercase) && !before.is_empty() && !before.ends_with(['.', '!', '?', ':']);
            found.push(Mistake { range, chars, word, suggestions, name });
        }
        found
    }

    pub fn add_word(&mut self, word: &str) {
        self.custom.insert(word.to_lowercase());
    }
}

/// Dropping a letter is a more common slip than adding a wrong one at the end, so "goldn" should
/// give "golden" before "gold". A doubled last letter ("runn") usually is one too many, though.
fn prefer_missing_letter(word: &str, suggestions: &mut [String]) {
    let letters: Vec<char> = word.chars().collect();
    let doubled = letters.len() > 1 && letters[letters.len() - 1] == letters[letters.len() - 2];
    if doubled || !suggestions.first().is_some_and(|s| word.starts_with(s.as_str())) {
        return;
    }
    let adds_one = |s: &String| {
        let mut rest = s.chars();
        s.chars().count() == letters.len() + 1 && letters.iter().all(|c| rest.any(|r| r == *c))
    };
    if let Some(i) = suggestions.iter().position(adds_one) {
        suggestions[..=i].rotate_right(1);
    }
}

/// How many letters must be added, removed, replaced or swapped with a neighbour.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            d[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                let same = usize::from(a[i - 1] != b[j - 1]);
                let mut best = (d[i - 1][j] + 1).min(d[i][j - 1] + 1).min(d[i - 1][j - 1] + same);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    best = best.min(d[i - 2][j - 2] + 1);
                }
                best
            };
        }
    }
    d[a.len()][b.len()]
}

/// Replaces every mistake that has a safe correction.
pub fn fix_all(text: &mut String, mistakes: &[Mistake]) {
    // From the end, so earlier ranges stay valid.
    for m in mistakes.iter().rev() {
        if let Some(fix) = m.sure_fix() {
            text.replace_range(m.range.clone(), fix);
        }
    }
}

/// Byte and character ranges of the words worth checking: not single letters, numbers, codes like
/// "35mm", or acronyms.
fn words(text: &str) -> Vec<(Range<usize>, Range<usize>)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let byte = |i: usize| chars.get(i).map_or(text.len(), |c| c.0);
    let apostrophe = |c: char| c == '\'' || c == '’';
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].1.is_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len()
            && (chars[i].1.is_alphanumeric()
                || apostrophe(chars[i].1) && chars.get(i + 1).is_some_and(|c| c.1.is_alphanumeric()))
        {
            i += 1;
        }
        let word = &chars[start..i];
        let letters = word.iter().all(|c| c.1.is_alphabetic() || apostrophe(c.1));
        let acronym = !word.iter().any(|c| c.1.is_lowercase());
        if word.len() > 1 && letters && !acronym {
            out.push((byte(start)..byte(i), start..i));
        }
    }
    out
}

/// The user's language first, then English, which prompts are usually written in.
fn languages() -> Vec<String> {
    let locale = ["LC_ALL", "LC_MESSAGES", "LANG"].iter().filter_map(|v| std::env::var(v).ok()).find(|v| !v.is_empty());
    let mut list: Vec<String> = locale.iter().filter_map(|l| l.split(['.', '@']).next()).map(str::to_string).collect();
    if !list.iter().any(|l| l.starts_with("en_")) {
        list.push("en_US".into());
        list.push("en_GB".into());
    }
    list
}

fn load(language: &str) -> Option<Dictionary> {
    let user = dirs::data_dir().map(|d| d.join("hunspell"));
    let system = ["/usr/share/hunspell", "/usr/share/myspell/dicts", "/usr/share/myspell"].map(PathBuf::from);
    user.into_iter().chain(system).find_map(|dir| {
        let read = |ext: &str| read_text(&dir.join(format!("{language}.{ext}")));
        Dictionary::new(&read("aff")?, &read("dic")?).ok()
    })
}

/// Older dictionaries are often Latin-1 rather than UTF-8.
fn read_text(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    Some(String::from_utf8(bytes).unwrap_or_else(|e| e.as_bytes().iter().map(|&b| b as char).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speller() -> Speller {
        let aff = "SET UTF-8\nTRY esianrtolcdugmphbyfvkwz\nREP 1\nREP ei ie\n";
        let dic = "9\na\nbeautiful\nfield\nof\nred\nflowers\ndon't\nin\nthe\n";
        let s = Speller::default();
        assert!(s.dictionaries.set(vec![Dictionary::new(aff, dic).unwrap()]).is_ok());
        s
    }

    #[test]
    fn finds_and_fixes_mistakes() {
        let mut s = speller();
        let mut text = "A beautful feild of red flowers, in the Ghibbli".to_string();
        let found = s.check(&text, None);
        assert_eq!(found.iter().map(|m| m.word.as_str()).collect::<Vec<_>>(), ["beautful", "feild", "Ghibbli"]);
        fix_all(&mut text, &found);
        assert_eq!(text, "A beautiful field of red flowers, in the Ghibbli");
    }

    #[test]
    fn ranks_and_limits_corrections() {
        let mut list = ["gold", "golds", "golden"].map(String::from);
        prefer_missing_letter("goldn", &mut list);
        assert_eq!(list, ["golden", "gold", "golds"]);
        let mut list = ["run", "runny"].map(String::from);
        prefer_missing_letter("runn", &mut list);
        assert_eq!(list[0], "run");
        assert_eq!((distance("lihgt", "light"), distance("feild", "field"), distance("", "ab")), (1, 1, 2));
        assert!(distance("Ghibli", "Bligh") > 2);

        // Capitalised words are corrected at the start of a sentence, but not where they may be names.
        let mut s = speller();
        let found = s.check("Beautful red. Beautful Feild", None);
        assert_eq!(found.iter().map(|m| m.sure_fix().is_some()).collect::<Vec<_>>(), [true, true, false]);
    }

    #[test]
    fn skips_what_is_not_a_word() {
        let mut s = speller();
        assert_eq!(s.check("don’t 35mm f8 4k HDR bokeh 'red' the-field", None), []);
        // Still typing the last word.
        assert_eq!(s.check("red flowe", Some(9)), []);
        assert_eq!(s.check("red flowe", Some(3)).len(), 1);
    }

    #[test]
    fn ranges_handle_other_alphabets_and_added_words() {
        let mut s = speller();
        let text = "“été” rd";
        let found = s.check(text, None);
        assert_eq!(found.iter().map(|m| &text[m.range.clone()]).collect::<Vec<_>>(), ["été", "rd"]);
        assert_eq!(found[0].chars, 1..4);
        s.add_word("Été");
        assert_eq!(s.check(text, None).len(), 1);
    }

    /// Without a dictionary nothing is flagged.
    #[test]
    fn no_dictionary_means_no_mistakes() {
        assert_eq!(Speller::default().check("xqzt", None), []);
    }

    /// Timing and quality with the real dictionary. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "needs a system dictionary"]
    fn system_dictionary() {
        let t = std::time::Instant::now();
        let dictionary = load("en_US").unwrap();
        println!("load {:?}", t.elapsed());
        let mut s = Speller::default();
        assert!(s.dictionaries.set(vec![dictionary]).is_ok());
        let unneeded: Vec<_> = PROMPT_WORDS.iter().filter(|w| s.dictionaries.get().unwrap()[0].check(w)).collect();
        println!("already known: {unneeded:?}");
        let text = "A beutiful montain landscpae at sunrize, definately photorealistc, soft goldn lihgt, colour, Studio Ghibli, bokeh, 35mm";
        for _ in 0..2 {
            let t = std::time::Instant::now();
            let found = s.check(text, None);
            println!("check {:?}", t.elapsed());
            for m in found {
                println!("  {} -> {:?}", m.word, m.suggestions);
            }
        }
    }
}
