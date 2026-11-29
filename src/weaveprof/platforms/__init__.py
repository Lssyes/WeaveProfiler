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
    text = resources.files(__package__).joinpath(f"{name}.json").read_text(encoding="utf-8")
    return Platform.model_validate_json(text)


def vendor_of(platform: Platform) -> Vendor:
    """The vendor implementation this device uses."""
    return {vendor.name: vendor for vendor in VENDORS}[platform.vendor]
