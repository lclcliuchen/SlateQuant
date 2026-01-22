"""Use one public token split with preparation and causal scoring."""

from hashlib import sha256

from slatequant import (
    LocalTokenizer,
    TextFormat,
    TokenPartitions,
    TokenSplit,
    TokenSplitReport,
    VerifiedTokenSplit,
    iter_causal_windows,
    iter_stock_token_documents,
    open_token_split,
    prepare_text_documents,
    split_token_documents,
    verify_token_split,
)


def test_prepare_and_validate_repeated_byte_documents(tmp_path):
    raw = tmp_path / "raw.txt"
    documents = [f"Cycle {i}. 确认?" for i in range(200)]
    raw.write_text("\n".join(documents + documents[::-1]) + "\n", encoding="utf-8")
    tokens = tmp_path / "all.jsonl"
    text = prepare_text_documents(
        raw,
        tokens,
        LocalTokenizer(None, vocabulary_size=256),
        options=TextFormat(format="lines"),
    )
    folder = tmp_path / "parts"
    split = TokenSplit(fit=6, ranking=2, held_out=2, seed=52722)
    generated = split_token_documents(
        tokens,
        folder,
        split=split,
        vocabulary_size=256,
        expected_input_sha256=text.output.sha256,
    )
    assert isinstance(generated, TokenSplitReport)
    assert isinstance(generated.outputs, TokenPartitions)
    checked = verify_token_split(folder, expected_manifest_sha256=generated.sha256)
    assert checked == generated
    assert checked.input_sha256 == sha256(tokens.read_bytes()).hexdigest()
    seen = {}
    for role, name in checked.manifest()["files"].items():
        output = getattr(checked.outputs, role)
        retained = list(iter_stock_token_documents(folder / name))
        for record in retained:
            decoded = bytes(record.tokens).decode("utf-8")
            assert decoded in documents
            assert seen.setdefault(decoded, role) == role == split.role(record)
        assert len(retained) == output.documents
        assert (
            sum(
                int(window.score_mask.sum())
                for record in retained
                for window in iter_causal_windows(record, context_size=7, stride=3)
            )
            == output.scored_tokens
        )
    assert set(seen) == set(documents)
    with open_token_split(folder, expected_manifest_sha256=generated.sha256) as streams:
        assert isinstance(streams, VerifiedTokenSplit)
        for role in streams.report.split.roles:
            samples = streams.documents(role)
            assert all(
                seen[bytes(row.tokens).decode("utf-8")] == role for row in samples
            )
    assert streams.report == generated
