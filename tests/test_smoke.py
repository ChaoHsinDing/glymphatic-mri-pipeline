"""Smoke tests wiring the working-tree package and the BIDS fixture factory."""

import glym
from glym.validate import SubjectCapabilities, validate_subject


def test_package_version_is_a_string():
    assert isinstance(glym.__version__, str)
    assert glym.__version__


def test_make_bids_subject_builds_a_validatable_subject(make_bids_subject):
    subj = make_bids_subject()
    caps = validate_subject(subj)
    assert isinstance(caps, SubjectCapabilities)
    assert caps.subject_id == "sub-01"
    assert caps.dwi.has_dwi is True
    assert caps.t1.has_t1 is True
