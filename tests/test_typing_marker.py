from pathlib import Path

import slatequant


def test_package_ships_a_pep_561_marker():
    marker = Path(slatequant.__file__).with_name("py.typed")
    assert marker.is_file()
