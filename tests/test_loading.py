import codecs

import pytest
from conftest import CORPUS

from docs_rag.loading import LoadError, load_document


def test_text_is_the_unmodified_file():
    data = codecs.BOM_UTF8 + "# Größe\r\n\r\nnaïve 🫖 text\r\n".encode()
    assert load_document("a.md", data).text.encode() == data


def test_heading_path_follows_nesting():
    text = "intro\n# A\none\n## B\ntwo\n### C\nthree\n## D\nfour\n"
    document = load_document("a.md", text.encode())
    words = ("intro", "one", "two", "three", "four")
    paths = [document.heading_path(text.index(word)) for word in words]
    assert paths == ["", "A", "A > B", "A > B > C", "A > D"]


@pytest.mark.parametrize("fence", ["\x60\x60\x60", "~~~~"])
def test_comments_in_code_blocks_are_not_headings(fence):
    text = f"# Real\n{fence}bash\n# comment\n{fence}\n## Also real\n"
    titles = [h.title for h in load_document("a.md", text.encode()).headings]
    assert titles == ["Real", "Also real"]


def test_txt_files_have_no_headings():
    assert load_document("a.txt", b"# not a heading\n").headings == ()


def test_pdf_offsets_map_to_pages():
    path = "product/warranty.pdf"
    document = load_document(path, (CORPUS / path).read_bytes())
    assert document.page(document.text.index("36 months")) == 1
    assert document.page(document.text.index("lightning")) == 2
    assert document.page(document.text.index("inspection fee")) == 3


@pytest.mark.parametrize(
    ("name", "data"), [("a.txt", b"\xff\xfe\x00"), ("a.pdf", b"not a pdf"), ("b.pdf", b"")]
)
def test_unreadable_files_raise_load_error(name, data):
    with pytest.raises(LoadError):
        load_document(name, data)
