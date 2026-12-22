# Desktop builds

Use the [native workflow](../.github/workflows/desktop.yml) for regular builds. Run from a clean checkout with Python 3.11 and uv. The Windows installer uses Inno Setup 6. The Mac job uses hdiutil. Keep all generated files under build/ and dist/.

## Experimental cross-build used for beta 1

On a Windows host with no Mac runner available, the fallback builds a UDIF image containing a Rock Ridge volume. It stores the Python runtime and app dependencies as two archives. The first launch extracts them to a version-specific directory under the user's Library/Application Support/PDF to EPUB. This path differs from the native workflow.

1. Create build/ and dist/. Run `uv pip install --target build/dmgtools pycdlib`.
2. Choose `aarch64` or `x86_64` for ARCH. From `uv python list --all-platforms --all-arches --show-urls 3.11`, download the corresponding macOS CPython install_only_stripped tarball to build/ARCH.tar.gz. Beta 1 used CPython 3.11.18 (20261110).
3. Replace ARCH in the following commands. Build one architecture at a time in a fresh staging directory.

```sh
uv pip install --python-version 3.11 --python-platform ARCH-apple-darwin --target build/ARCH --only-binary=:all: -r requirements.txt
python desktop/payload.py ARCH
python desktop/mkdmg.py ARCH
```

The scripts check the interpreter architecture, required files and launcher mode. Test the outer image with 7-Zip and verify mounting, launching, conversion and quitting on both Mac architectures before a stable release. No signing or notarization is configured.
