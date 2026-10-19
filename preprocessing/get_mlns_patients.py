import glob
from pathlib import Path, PurePath

from preprocessing.models import Patient


# Gets patients from https://www.cancerimagingarchive.net/collection/mediastinal-lymph-node-seg/ dataset


path = "/media/vahe/Samsung SSD980/imaging_project/unlabeled_cts/manifest-1724359862867"
studies = Path(path).glob( "*/*/*")


def get_mlns_patients() -> list[Patient]:
    # print([s for s in studies])

    patients = []

    for p in studies:
        print(p)
        parent = PurePath(p.resolve().parent).name # mm-dd-yyyy-NA-NA-xxxx folder


        patient = Patient(parent, "", "")

        # print([i for i in sorted(p.iterdir())])
        for f in sorted(p.iterdir()): # dicom directories
            dirname = PurePath(f).name

            if patient.series == "" and "-NA-" in dirname:
                patient.series = f
            else:

            # if "Segmentation" in dirname:
                patient.segmentation = f


        patients.append(patient)

    return patients

    return []



if __name__ == "__main__":
    ps = get_mlns_patients()

    print("\n".join([f"{p}" for p in ps]))