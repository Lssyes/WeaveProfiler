"""Platforms: the devices and vendors the engine knows (Spec 9).

Responsible for: loading a device description by name and finding the vendor
implementation it names.
Not responsible for: detecting which device a machine has (doctor).
"""

from importlib import resources

from weaveprof.platforms.base import Platform, Vendor
from weaveprof.platforms.nvidia import Nvidia

VENDORS: tuple[Vendor, ...] = (Nvidia(),)


def load(name: str) -> Platform:
    """The description stored in `<name>.json` next to this file."""
    file = resources.files(__package__).joinpath(f"{name}.json")
    if not file.is_file():
        raise ValueError(f"no device description named {name!r}")
    return Platform.model_validate_json(file.read_text(encoding="utf-8"), by_name=False)


def known() -> tuple[str, ...]:
    """The names of the device descriptions there are."""
    files = resources.files(__package__).iterdir()
    return tuple(sorted(f.name[: -len(".json")] for f in files if f.name.endswith(".json")))


def vendor_of(platform: Platform) -> Vendor:
    """The vendor implementation this device uses."""
    vendors = {vendor.name: vendor for vendor in VENDORS}
    if platform.vendor not in vendors:
        raise ValueError(
            f"device {platform.name!r} names vendor {platform.vendor!r}; known: {sorted(vendors)}"
        )
    return vendors[platform.vendor]
