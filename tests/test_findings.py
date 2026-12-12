"""The layered findings stay consistent (FINDINGS.md, CLAUDE.md Findings; #67).

`FINDINGS.md` is the index and `findings/Cn.md` the full log. The index may only summarise the
log, never run ahead of it: every link and lesson in the log has exactly one index line, every
index link resolves, and an index line does not report a result for a link that is still only
`predicted` in the log. Whether a one line is *accurate* stays a reviewer's job.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "FINDINGS.md"
LOG_DIR = ROOT / "findings"

ANCHOR = re.compile(r'<a id="([^"]+)"></a>')
INDEX_LINK = re.compile(r"\(findings/(C\d+)\.md#([^)\s]+)\)")
RESULT_WORDS = re.compile(r"\b(scored|held|hold|refuted|supported|fixed)\b", re.IGNORECASE)


def log_files():
    return sorted(LOG_DIR.glob("C*.md"))


def anchors():
    """{(chain, anchor): text of the line that carries it}."""
    out = {}
    for path in log_files():
        for line in path.read_text().splitlines():
            for a in ANCHOR.findall(line):
                key = (path.stem, a)
                assert key not in out, f"duplicate anchor {key}"
                out[key] = line
    return out


def index_rows():
    """[(chain, anchor, the whole index line)] for every link into the log."""
    rows = []
    for line in INDEX.read_text().splitlines():
        for chain, anchor in INDEX_LINK.findall(line):
            rows.append((chain, anchor, line))
    return rows


class TestFindingsLayers(unittest.TestCase):
    def test_every_index_link_resolves(self):
        known = anchors()
        missing = sorted({(c, a) for c, a, _ in index_rows()} - set(known))
        self.assertEqual(missing, [], "index links with no anchor in findings/")

    def test_every_link_and_lesson_has_one_index_line(self):
        """One line per anchor in the 'Index' and 'Lessons' tables (the progress table and the
        chain states may link to the same anchors as well)."""
        table_rows = [(c, a) for c, a, line in index_rows()
                      if re.match(r"^\| \[(\d+[a-z]?|L\d+)\]\(findings/", line)]
        counts = {}
        for key in table_rows:
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(sorted(k for k in anchors() if counts.get(k, 0) == 0), [], "not indexed")
        self.assertEqual(sorted(k for k, n in counts.items() if n > 1), [], "indexed twice")

    def test_index_does_not_run_ahead_of_the_log(self):
        """A link still only `predicted` in the log has no result in its index line: the
        mistake #68's review found (C5 link 2 scored in the index, not yet in the log)."""
        known = anchors()
        ahead = []
        for chain, anchor, line in index_rows():
            if not re.match(r"^\| \[\d+[a-z]?\]\(findings/", line):
                continue
            log_line = known.get((chain, anchor), "")
            only_predicted = "`predicted`" in log_line and "→" not in log_line
            status = line.split("|")[2]
            if only_predicted and RESULT_WORDS.search(status):
                ahead.append((chain, anchor, status.strip()))
        self.assertEqual(ahead, [], "index reports a result the log does not have")

    def test_the_check_catches_a_result_the_log_lacks(self):
        """The rule above, on a made-up pair, so a change to the parsing cannot silence it."""
        log_line = '2. <a id="c5-2"></a>`predicted`: **a learned helmsman**'
        status = " scored, 2/6 held "
        self.assertTrue("`predicted`" in log_line and "→" not in log_line and RESULT_WORDS.search(status))


if __name__ == "__main__":
    unittest.main()
