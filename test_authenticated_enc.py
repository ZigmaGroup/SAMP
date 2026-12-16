"""AE for relayed shares: associated data binds (kind, round, sender, recipient)."""

import os

import pytest

from encryption.authenticated_enc import (
    AEDec_message,
    AEnc_message,
    ShareAuthenticationError,
    share_associated_data,
)

KEY = os.urandom(32)
SHARES = [123, 456, 2**31 - 2]


def sealed(round_id=3, sender=1, recipient=2, kind="offset-share"):
    return AEnc_message(KEY, SHARES, share_associated_data(kind, round_id, sender, recipient))


def test_share_opens_in_its_own_context():
    assert AEDec_message(KEY, sealed(), share_associated_data("offset-share", 3, 1, 2)) == SHARES


@pytest.mark.parametrize(
    "context",
    [
        ("offset-share", 4, 1, 2),  # another round (replay)
        ("offset-share", 3, 0, 2),  # another sender
        ("offset-share", 3, 1, 0),  # another recipient (redirect)
        ("offset-share", 3, 2, 1),  # reversed pair
        ("summed-offset-share", 3, 1, 2),  # another message kind
    ],
    ids=["round", "sender", "recipient", "reversed", "kind"],
)
def test_share_is_rejected_in_any_other_context(context):
    with pytest.raises(ShareAuthenticationError):
        AEDec_message(KEY, sealed(), share_associated_data(*context))


def test_tampered_share_and_wrong_key_are_rejected():
    ciphertext = sealed()
    aad = share_associated_data("offset-share", 3, 1, 2)
    flipped = ciphertext[:20] + bytes([ciphertext[20] ^ 1]) + ciphertext[21:]
    with pytest.raises(ShareAuthenticationError):
        AEDec_message(KEY, flipped, aad)
    with pytest.raises(ShareAuthenticationError):
        AEDec_message(os.urandom(32), ciphertext, aad)


def test_associated_data_is_required_and_unambiguous():
    with pytest.raises(TypeError):
        AEnc_message(KEY, SHARES)  # noqa: the context is mandatory
    with pytest.raises(ValueError):
        AEnc_message(KEY, SHARES, b"")
    # Length-prefixed kind: no two contexts share an encoding.
    assert share_associated_data("ab", 1, 2, 3) != share_associated_data("a", 1, 2, 3)
    assert share_associated_data("x", 1, 2, 3) != share_associated_data("x", 1, 3, 2)
