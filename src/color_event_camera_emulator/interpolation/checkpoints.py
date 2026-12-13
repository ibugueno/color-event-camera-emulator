"""Provenance for the checkpoints recovered from the paper implementation."""

CHECKPOINTS = {
    2: ("1IZe-39ZuXy3OheGJC-fT3shZocGYuNdH", "45509c279355866b46021b112301c4d1862e13569b4e0d58d826171d94695412"),
    4: ("1GARJK0Ti1gLH_O0spxAEqzbMwUKqE37S", "96457c15d88c933e16def8df6632cc4ecb85551b9405109559bb8cc747e09651"),
    8: ("1xoZqWJdIOjSaE2DtH4ifXKlRwFySm5Gq", "796b93f234d9b71d388b604de5133031d0c379e6a8c0d70f803abec3ca5e3c55"),
}


def digest(path):
    import hashlib

    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()
