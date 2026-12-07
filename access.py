import hmac
import os
import re

NAME_PATTERN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$')


def passcode_configured():
    return bool(os.environ.get('DATAINSIGHT_PASSCODE'))


def verify_passcode(entered):
    expected = os.environ.get('DATAINSIGHT_PASSCODE', '')
    if not expected:
        return True
    return hmac.compare_digest(str(entered).encode('utf-8'), expected.encode('utf-8'))


def valid_name(name):
    return bool(NAME_PATTERN.fullmatch(str(name)))
