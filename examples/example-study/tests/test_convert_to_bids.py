"""Unit tests for the example-study DICOM→BIDS PHI scrubber."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_to_bids import PHI_KEYS, scrub_phi


def test_scrub_phi_removes_all_phi_keys(tmp_path):
    sidecar = tmp_path / "sidecar.json"
    payload = {
        "PatientName": "Doe, Jane",
        "PatientID": "TEST0001",
        "PatientBirthDate": "1990-01-01",
        "PatientSex": "F",
        "InstitutionName": "Example General Hospital",
        "InstitutionAddress": "123 Example Street",
        "StationName": "SCANNER01",
        "DeviceSerialNumber": "00000000",
        "InstitutionalDepartmentName": "Radiology",
        "ReferringPhysicianName": "Dr. Referring",
        "PerformingPhysicianName": "Dr. Performing",
        "OperatorsName": "Tech One",
        "AcquisitionDateTime": "1990-01-01T00:00:00",
        "RepetitionTime": 3.2,
        "EchoTime": 0.09,
    }
    sidecar.write_text(json.dumps(payload))
    scrub_phi(sidecar)
    out = json.loads(sidecar.read_text())
    for key in PHI_KEYS:
        assert key not in out
    # Non-PHI acquisition params are preserved.
    assert out["RepetitionTime"] == 3.2
    assert out["EchoTime"] == 0.09


def test_phi_keys_cover_patient_and_institution_fields():
    for key in (
        "PatientName", "PatientID", "PatientBirthDate",
        "InstitutionName", "InstitutionAddress", "StationName",
        "DeviceSerialNumber", "ReferringPhysicianName",
        "PerformingPhysicianName", "OperatorsName",
        "AcquisitionDateTime", "StudyDate",
    ):
        assert key in PHI_KEYS
