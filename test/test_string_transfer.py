#!/usr/bin/env python3
#
# Copyright (c) Bo Peng and the University of Texas MD Anderson Cancer Center
# Distributed under the terms of the 3-clause BSD License.
"""Strings transferred between SoS and Scilab must stay data (issue #4).

These tests run the generated statements with scilab-cli, without a notebook.
"""
import asyncio
import shutil
import subprocess

import pytest
from sos.utils import env

from sos_scilab.kernel import scilab_init_statements, sos_scilab

pytestmark = pytest.mark.skipif(
    not shutil.which('scilab-cli'), reason='Scilab is not available')

STRINGS = [
    '',
    'plain',
    'a\'b"c',
    'line1\nline2\r\n\tend',
    'back\\slash\\n',
    'é中😀',
    'long \'"\\ ' * 100,
    # would run code if the quotes ended the Scilab literal
    'x\'; mprintf("INJECTED"); //',
    # would run code if the quotes ended the Python literal
    'x" + __import__("os").abort() + r"',
    # the removal of ANSI sequences must not eat an escaping character
    'x\x1b["+__import__("os").abort()#',
]


class ScilabProcess:
    """The part of the SoS kernel used by sos_scilab, backed by scilab-cli"""

    def __init__(self):
        self.statements = []

    def run_scilab(self, code):
        script = '\n'.join([scilab_init_statements, *self.statements,
                            'mprintf("@@\\n");', code,
                            'mprintf("@@\\n");', 'exit', ''])
        output = subprocess.run(['scilab-cli', '-nb'], input=script, text=True,
                                capture_output=True, timeout=120,
                                check=True).stdout
        return output.split('@@\n')[1]

    async def run_cell(self, code, *args, **kwargs):
        self.statements.append(code + ';')

    def get_response(self, code, *args, **kwargs):
        return [('stream', {'text': self.run_scilab(code)})]

    def warn(self, message):
        raise AssertionError(message)


def transfer_to_scilab(value):
    kernel = ScilabProcess()
    env.sos_dict.set('var', value)
    asyncio.run(sos_scilab(kernel).get_vars(['var']))
    return kernel


def transfer_to_sos(kernel, name):
    return sos_scilab(kernel).put_vars([name])[name]


@pytest.mark.parametrize('value', STRINGS)
def test_string_round_trip(value):
    kernel = transfer_to_scilab(value)
    assert 'INJECTED' not in kernel.run_scilab('')
    assert transfer_to_sos(kernel, 'var') == value


def test_string_array():
    values = STRINGS[1:]
    kernel = transfer_to_scilab(values)
    assert transfer_to_sos(kernel, 'var') == values
    kernel.statements.append("col = var';")
    assert transfer_to_sos(kernel, 'col') == values


def test_mixed_list():
    kernel = transfer_to_scilab([1, 'a\nb'])
    kernel.statements.append("ok = var(1) == 1 & var(2) == 'a' + ascii(10) + 'b';")
    assert transfer_to_sos(kernel, 'ok') is True


def test_struct():
    kernel = ScilabProcess()
    kernel.statements.append(
        "s = struct(); s('a\"\"b') = 'c\"\"d'; s('e') = 'f';")
    assert transfer_to_sos(kernel, 's') == {'a"b': 'c"d', 'e': 'f'}


def test_cell():
    kernel = ScilabProcess()
    kernel.statements.append("c = {'a\"\"b', 'c'};")
    assert transfer_to_sos(kernel, 'c') == ['a"b', 'c']
