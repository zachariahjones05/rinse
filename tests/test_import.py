import rinse


def test_version():
    assert isinstance(rinse.__version__, str)
    assert rinse.__version__
