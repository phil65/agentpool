def test_format_size_promotes_when_rounded_kilobytes_reach_next_unit() -> None:
    from agentpool_toolsets.fsspec_toolset.helpers import format_size

    assert format_size(1048575) == "1.0 MB"
    assert format_size(1048525) == "1.0 MB"
    assert format_size(1048524) == "1023.9 KB"
    assert format_size(524288) == "512.0 KB"
    assert format_size(1024) == "1.0 KB"
    assert format_size(1) == "1 B"
