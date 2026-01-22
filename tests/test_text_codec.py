"""Verify offline conversion without downloading a model or vocabulary."""

from hashlib import sha256

import pytest

from slatequant.text_codec import LocalTokenizer


@pytest.fixture
def local_json(tmp_path):
    t = pytest.importorskip("tokenizers")
    vocab = {"h": 0, "i": 1, "hi": 2, "!": 3, "世": 4, "界": 5, "世界": 6, "<unk>": 7}
    tokenizer = t.Tokenizer(
        t.models.BPE(vocab, [("h", "i"), ("世", "界")], unk_token="<unk>")
    )
    tokenizer.add_special_tokens(["<extra>"])
    tokenizer.enable_padding(length=8)
    tokenizer.enable_truncation(max_length=1)
    source = tmp_path / "tokenizer.json"
    tokenizer.save(str(source))
    return source


def test_byte_tokenizer_needs_no_file():
    codec = LocalTokenizer(None, vocabulary_size=256)
    assert codec.kind == "utf8-bytes" and codec.vocabulary_size == 256
    assert codec.tokenizer_sha256 is None
    for size in [False, -1, 255, 2**63 + 1]:
        with pytest.raises(ValueError):
            LocalTokenizer(None, vocabulary_size=size)


def test_json_identity_and_limits_include_added_tokens(local_json):
    raw = local_json.read_bytes()
    codec = LocalTokenizer(local_json, vocabulary_size=9, max_tokenizer_bytes=len(raw))
    assert (
        codec.kind == "tokenizer-json"
        and codec.tokenizer_sha256 == sha256(raw).hexdigest()
    )
    assert codec.vocabulary_size == 9
    assert local_json.read_bytes() == raw
    with pytest.raises(ValueError, match="vocabulary"):
        LocalTokenizer(local_json, vocabulary_size=8)
    with pytest.raises(ValueError, match="byte limit"):
        LocalTokenizer(local_json, vocabulary_size=9, max_tokenizer_bytes=len(raw) - 1)


@pytest.mark.parametrize("payload", [b"", b"\xff", b'{"version":"1.0"}'])
def test_invalid_tokenizer_rejected(tmp_path, payload):
    pytest.importorskip("tokenizers")
    file = tmp_path / "broken"
    file.write_bytes(payload)
    with pytest.raises(ValueError, match="tokenizer JSON"):
        LocalTokenizer(file, vocabulary_size=9)
    with pytest.raises(ValueError, match="file"):
        LocalTokenizer(tmp_path, vocabulary_size=9)


def test_nonzero_bpe_dropout_cannot_change_calibration_runs(tmp_path):
    t = pytest.importorskip("tokenizers")
    source = tmp_path / "random"
    t.Tokenizer(t.models.BPE({"a": 0, "aa": 1}, [("a", "a")], dropout=0.25)).save(
        str(source)
    )
    with pytest.raises(ValueError, match="dropout"):
        LocalTokenizer(source, vocabulary_size=2)


def test_byte_inputs_preserve_spaces_endings_and_multibyte_text():
    from slatequant import LocalTokenizer as PublicTokenizer

    codec = PublicTokenizer(None, vocabulary_size=256)
    text = "  世界 café\t\n\x00!"
    raw = text.encode()
    assert codec.encode("", max_tokens=1) == ()
    assert bytes(codec.encode(text, max_tokens=len(raw))) == raw
    with pytest.raises(ValueError, match="token limit"):
        codec.encode(text, max_tokens=len(raw) - 1)
    with pytest.raises(TypeError, match="Unicode"):
        codec.encode(raw)
    with pytest.raises(ValueError, match="Unicode"):
        codec.encode("\udfff")


def test_encoding_uses_the_whole_loaded_tokenizer_without_inherited_limits(local_json):
    codec = LocalTokenizer(local_json, vocabulary_size=9)
    local_json.unlink()
    assert codec.encode("hi世界!") == (2, 6, 3)
    assert codec.encode("hi<extra>hi") == (2, 8, 2)
    assert codec.encode("o") == (7,)
    assert codec.encode("") == ()
    with pytest.raises(ValueError, match="token limit"):
        codec.encode("hi!hi!", max_tokens=3)
    with pytest.raises(ValueError):
        codec.encode("hi", max_tokens=True)


def test_character_boundary_masks_whole_utf8_prefix_including_multibyte_text():
    from slatequant import iter_causal_windows

    codec = LocalTokenizer(None, vocabulary_size=256)
    text = "中🙂ß!"
    doc = codec.document(text, score_from=2)
    assert bytes(doc.tokens) == text.encode()
    assert doc.score_mask == (False,) * 7 + (True,) * 3
    assert codec.document(text).score_mask is None
    assert codec.document(text, score_from=len(text)).score_mask == (False,) * 10
    windows = iter_causal_windows(doc, context_size=4, stride=2)
    labels = [w.input_ids[w.score_mask].tolist() for w in windows]
    assert bytes(token for chunk in labels for token in chunk) == "ß!".encode()


def test_merged_subword_boundary_is_checked_on_the_full_text(local_json):
    codec = LocalTokenizer(local_json, vocabulary_size=9)
    text = "hi世界!"
    doc = codec.document(text, score_from=2)
    assert doc.tokens == codec.encode(text) == (2, 6, 3)
    assert doc.score_mask == (False, True, True)
    assert codec.document(text, score_from=4).score_mask == (False, False, True)
    for offset in (1, 3):
        with pytest.raises(ValueError, match="crosses"):
            codec.document(text, score_from=offset)


@pytest.mark.parametrize("offset", [-1, 3, 1.0, True])
def test_invalid_prediction_boundaries_are_not_rounded(offset):
    codec = LocalTokenizer(None, vocabulary_size=256)
    with pytest.raises(ValueError, match="boundary"):
        codec.document("xy", score_from=offset)


def test_explicit_boundary_tokens_include_eos_as_a_target_and_consume_capacity(
    local_json,
):
    from slatequant import iter_causal_windows

    codec = LocalTokenizer(local_json, vocabulary_size=16)
    doc = codec.document(
        "hi世界!", score_from=2, bos_token_id=9, eos_token_id=10, max_tokens=5
    )
    assert doc.tokens == (9, 2, 6, 3, 10)
    assert doc.score_mask == (False, False, True, True, True)
    assert codec.document("hi", score_from=2, eos_token_id=8).score_mask == (
        False,
        True,
    )
    (first,) = iter_causal_windows(codec.document("hi", bos_token_id=0), context_size=2)
    assert first.score_mask.tolist() == [False, True]
    with pytest.raises(ValueError, match="token limit"):
        codec.document("hi世界!", bos_token_id=9, eos_token_id=10, max_tokens=4)
    with pytest.raises(ValueError, match="token limit"):
        codec.document("", bos_token_id=9, eos_token_id=10, max_tokens=1)


@pytest.mark.parametrize("special", [-1, 256, True, 1.5])
def test_special_tokens_must_fit_even_for_an_empty_document(special):
    codec = LocalTokenizer(None, vocabulary_size=256)
    with pytest.raises(ValueError, match="Special token"):
        codec.document("", bos_token_id=special)
    with pytest.raises(ValueError, match="Special token"):
        codec.document("", eos_token_id=special)


def test_large_limits_do_not_preallocate_the_maximum(local_json):
    link = local_json.with_name("vocabulary")
    link.symlink_to(local_json.name)
    codec = LocalTokenizer(link, vocabulary_size=9, max_tokenizer_bytes=10**30)
    assert codec.encode("hi!") == (2, 3)
    assert codec.tokenizer_sha256 == sha256(local_json.read_bytes()).hexdigest()


def test_detects_same_size_edits_while_loading_a_vocabulary(local_json, monkeypatch):
    import os

    from slatequant import text_codec

    initial = local_json.stat()
    original = text_codec._revision
    snapshots = []

    def revision(stream):
        result = original(stream)
        snapshots.append(result)
        if len(snapshots) == 1:
            data = local_json.read_bytes().replace(b"hi", b"ij")
            local_json.write_bytes(data)
            os.utime(
                local_json,
                ns=(initial.st_atime_ns, initial.st_mtime_ns + 2_000_000_000),
            )
        return result

    monkeypatch.setattr(text_codec, "_revision", revision)
    with pytest.raises(ValueError, match="changed during reading"):
        LocalTokenizer(local_json, vocabulary_size=9)
    assert len(snapshots) == 2 and snapshots[0][2] == snapshots[1][2]


def test_byte_decode_requires_complete_unicode_and_excludes_padding_rows():
    codec = LocalTokenizer(None, vocabulary_size=512)
    for text in ["", "hello\r\n", "中文 café 𐐀", "\x00\x01"]:
        assert codec.decode(iter(codec.encode(text))) == text
    with pytest.raises(UnicodeDecodeError):
        codec.decode([0xF0, 0x9F])
    with pytest.raises(ValueError, match="Raw byte"):
        codec.decode([256])


def test_json_decoder_retains_added_specials_and_rejects_unknown_rows(local_json):
    codec = LocalTokenizer(local_json, vocabulary_size=1 << 45)
    assert codec.decode([2]) == "hi"
    assert codec.decode([6]) == "世界"
    assert codec.decode([8]) == "<extra>"
    for token in (9, 1 << 40):
        with pytest.raises(ValueError, match="no entry"):
            codec.decode([token])


@pytest.mark.parametrize("bad", [-1, True, 1.0, 256])
def test_decode_only_accepts_integer_vocabulary_ids(bad):
    codec = LocalTokenizer(None, vocabulary_size=256)
    with pytest.raises(ValueError):
        codec.decode([bad])


def test_decoding_checks_limits_without_exhausting_unbounded_iterators():
    codec = LocalTokenizer(None, vocabulary_size=256)
    stream = iter(range(32, 112))
    with pytest.raises(ValueError, match="token limit"):
        codec.decode(stream, max_tokens=2)
    assert next(stream) == 35


def test_byte_encoding_remains_available_without_the_text_extra(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "tokenizers", None)
    codec = LocalTokenizer(None, vocabulary_size=256)
    assert codec.decode(codec.encode("abc")) == "abc"
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="text or stock extra"):
        LocalTokenizer(path, vocabulary_size=256)
